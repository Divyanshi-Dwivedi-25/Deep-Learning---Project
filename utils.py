"""Integration helpers for the repository's ViT + HCNM pipeline."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import ViT_B_16_Weights, vit_b_16

ROOT = Path(__file__).resolve().parent
FEATURE_FILE = ROOT / "uiuc_vit_features.npz"
DATA_ROOT = ROOT / "UIUC-Sports"


def device_name() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_features():
    if not FEATURE_FILE.exists():
        raise FileNotFoundError(f"Feature archive missing: {FEATURE_FILE}")
    with np.load(FEATURE_FILE, allow_pickle=False) as data:
        return {key: data[key] for key in ("X_train", "y_train", "X_test", "y_test")}


def load_class_names() -> list[str]:
    train = DATA_ROOT / "train"
    if train.is_dir():
        return sorted(p.name for p in train.iterdir() if p.is_dir())
    return []


def load_vit():
    """Use the same frozen pretrained ViT-B/16 and official inference transform."""
    from hcnm_model_uiuc_final import UncertaintyAwareHCNM

    device = torch.device(device_name())
    weights = ViT_B_16_Weights.DEFAULT
    model = vit_b_16(weights=weights)
    model.heads = torch.nn.Identity()
    model.to(device).eval()
    # Benchmark code uses five training features per class in each episode.
    features = load_features()
    rng = np.random.default_rng(1000)
    classes = sorted(np.unique(features["y_train"]).tolist())
    indices = []
    for label in classes:
        candidates = np.flatnonzero(features["y_train"] == label)
        if len(candidates) < 5:
            raise ValueError(f"Class {label} has fewer than five support examples.")
        indices.extend(rng.choice(candidates, size=5, replace=False).tolist())
    hcnm = UncertaintyAwareHCNM(sigma_init=0.45, dt=0.2, steps=15, adaptive_scale=True)
    hcnm.fit(features["X_train"][indices].tolist(), features["y_train"][indices].tolist())
    return model, weights.transforms(), hcnm, device, features


def predict_image(image: Image.Image, model, transform, hcnm, device):
    from hcnm_model_uiuc_final import cosine_distance, normalize

    start = time.perf_counter()
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        embedding = model(tensor)[0].detach().cpu().numpy().astype(np.float64)
    detail = hcnm.predict_one_with_uncertainty(embedding.tolist())
    label, activations = detail["label"], detail["activations"]
    elapsed = (time.perf_counter() - start) * 1000
    # HCNM's output is an activation vector, not a calibrated probability.
    scores = np.asarray(activations, dtype=float)
    # Keep HCNM's actual decision first, including the nearest-prototype
    # fallback case where all IT activations may be zero.
    activation_order = np.argsort(scores)[::-1]
    order = np.asarray([int(label), *[int(i) for i in activation_order if int(i) != int(label)]])
    query = normalize(embedding.tolist())
    rpn_distances = np.asarray([cosine_distance(query, point) for point in hcnm.rpns])
    return {
        "label": int(label), "scores": scores, "order": order,
        "embedding": embedding, "elapsed_ms": elapsed,
        "rpn_labels": np.asarray(hcnm.rpn_labels),
        "rpn_distances": rpn_distances,
        "uncertainty": detail["uncertainty"],
        "support_reliability": detail["support_reliability"],
        "nearest_prototype_distance": detail["nearest_prototype_distance"],
    }


def evaluate_hcnm(features):
    """Compare baseline and uncertainty-aware HCNM on the same fixed five-shot episode."""
    from hcnm_model_uiuc_final import HCNM, UncertaintyAwareHCNM
    from sklearn.metrics import classification_report, confusion_matrix

    y_train = features["y_train"]
    classes = sorted(np.unique(y_train).tolist())
    rng = np.random.default_rng(1000)
    ids = []
    for label in classes:
        candidates = np.flatnonzero(y_train == label)
        ids.extend(rng.choice(candidates, size=5, replace=False).tolist())
    support_x = features["X_train"][ids].tolist()
    support_y = y_train[ids].tolist()
    baseline = HCNM(sigma_init=0.45, dt=0.2, steps=15, adaptive_scale=True)
    baseline.fit(support_x, support_y)
    clf = UncertaintyAwareHCNM(sigma_init=0.45, dt=0.2, steps=15, adaptive_scale=True)
    clf.fit(support_x, support_y)
    # The existing test feature file was produced with the same official transform.
    predictions = []
    baseline_predictions = []
    top3_hits = 0
    baseline_top3_hits = 0
    uncertainty_scores = []
    for vector, target in zip(features["X_test"].tolist(), features["y_test"]):
        detail = clf.predict_one_with_uncertainty(vector)
        prediction, activations = detail["label"], detail["activations"]
        baseline_prediction, baseline_activations = baseline.predict_one(vector)
        predictions.append(prediction)
        baseline_predictions.append(baseline_prediction)
        uncertainty_scores.append(detail["uncertainty"])
        ranked = [prediction, *[c for _, c in sorted(zip(activations, clf.classes), reverse=True) if c != prediction]]
        baseline_ranked = [baseline_prediction, *[c for _, c in sorted(zip(baseline_activations, baseline.classes), reverse=True) if c != baseline_prediction]]
        top3_hits += int(target in ranked[:3])
        baseline_top3_hits += int(target in baseline_ranked[:3])
    predictions = np.asarray(predictions)
    baseline_predictions = np.asarray(baseline_predictions)
    truth = features["y_test"]
    report = classification_report(truth, predictions, labels=classes, output_dict=True, zero_division=0)
    baseline_report = classification_report(truth, baseline_predictions, labels=classes, output_dict=True, zero_division=0)
    return {
        "accuracy": float(np.mean(predictions == truth)),
        "top3_accuracy": float(top3_hits / len(truth)), "report": report,
        "confusion": confusion_matrix(truth, predictions, labels=classes),
        "classes": classes,
        "mean_uncertainty": float(np.mean(uncertainty_scores)),
        "baseline": {
            "accuracy": float(np.mean(baseline_predictions == truth)),
            "top3_accuracy": float(baseline_top3_hits / len(truth)),
            "report": baseline_report,
            "confusion": confusion_matrix(truth, baseline_predictions, labels=classes),
        },
    }


def dataset_inventory():
    rows = []
    for split in ("train", "test", "val", "validation"):
        folder = DATA_ROOT / split
        if not folder.is_dir():
            continue
        for class_dir in sorted(p for p in folder.iterdir() if p.is_dir()):
            images = [p for p in class_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
            rows.append({"split": split, "class": class_dir.name, "count": len(images), "samples": images[:4]})
    return rows
