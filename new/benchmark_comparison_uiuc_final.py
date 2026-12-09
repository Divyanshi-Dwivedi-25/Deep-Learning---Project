#!/usr/bin/env python3
"""
HCNM vs Baselines on the Real UIUC-Sports Dataset
=================================================

This benchmark uses precomputed ViT-B/16 image features extracted from:
    UIUC-Sports/train
    UIUC-Sports/test

Run hcnm_model.py first. It must create:
    uiuc_vit_features.npz

The benchmark evaluates 8-way, 5-shot episodes. In each episode, five
training examples are sampled per class from the official training split.
All examples from the official test split are used as query/test examples.

Methods:
    - 1-Nearest Neighbor (cosine distance)
    - Prototype / class-centroid classifier (cosine distance)
    - Linear centroid classifier (dot-product score)
    - HCNM

Important:
    The "Linear centroid" method is not a trained Linear SVM.
    Results are empirical results from this implementation and should
    not be described as an exact reproduction of the paper unless the
    experimental protocol and implementation have been independently
    checked against the paper.
"""

import math
import time
from pathlib import Path

import numpy as np

from hcnm_model import HCNM, cosine_distance, normalize, dot


# ================================================================
# 1. Baseline classifiers
# ================================================================

class CosineKNN:
    """1-Nearest Neighbor baseline using cosine distance."""

    def __init__(self):
        self.X = []
        self.y = []

    def fit(self, X, y):
        self.X = [normalize(x) for x in X]
        self.y = list(y)

    def predict(self, X_test):
        predictions = []

        for query in X_test:
            query = normalize(query)
            best_distance = float("inf")
            best_label = None

            for sample, label in zip(self.X, self.y):
                distance = cosine_distance(query, sample)

                if distance < best_distance:
                    best_distance = distance
                    best_label = label

            predictions.append(best_label)

        return predictions


class ProtoNet:
    """
    Prototype / class-centroid baseline.

    This is a simple centroid classifier in the embedding space;
    it is not a separately trained neural Prototypical Network.
    """

    def __init__(self):
        self.prototypes = {}

    def fit(self, X, y):
        classes = sorted(set(y))
        self.prototypes = {}

        for class_id in classes:
            class_samples = [
                sample
                for sample, label in zip(X, y)
                if label == class_id
            ]

            dimension = len(class_samples[0])
            centroid = [0.0] * dimension

            for sample in class_samples:
                for d in range(dimension):
                    centroid[d] += sample[d]

            centroid = [
                value / len(class_samples)
                for value in centroid
            ]

            self.prototypes[class_id] = normalize(centroid)

    def predict(self, X_test):
        predictions = []

        for query in X_test:
            query = normalize(query)
            best_distance = float("inf")
            best_class = None

            for class_id, prototype in self.prototypes.items():
                distance = cosine_distance(query, prototype)

                if distance < best_distance:
                    best_distance = distance
                    best_class = class_id

            predictions.append(best_class)

        return predictions


class LinearCentroidClassifier:
    """
    Class-centroid classifier using dot-product scores.

    Despite the historical benchmark label, this is not a trained
    max-margin SVM.
    """

    def __init__(self):
        self.weights = {}

    def fit(self, X, y):
        classes = sorted(set(y))
        self.weights = {}

        for class_id in classes:
            class_samples = [
                normalize(sample)
                for sample, label in zip(X, y)
                if label == class_id
            ]

            dimension = len(class_samples[0])
            weight = [0.0] * dimension

            for sample in class_samples:
                for d in range(dimension):
                    weight[d] += sample[d]

            self.weights[class_id] = normalize(weight)

    def predict(self, X_test):
        predictions = []

        for query in X_test:
            query = normalize(query)
            best_score = float("-inf")
            best_class = None

            for class_id, weight in self.weights.items():
                score = dot(query, weight)

                if score > best_score:
                    best_score = score
                    best_class = class_id

            predictions.append(best_class)

        return predictions


# ================================================================
# 2. Feature loading
# ================================================================

FEATURE_FILE = Path("uiuc_vit_features.npz")


def load_uiuc_features():
    """
    Load ViT features generated by hcnm_model.py.

    Expected arrays:
        X_train: (number_of_train_images, 768)
        y_train: (number_of_train_images,)
        X_test:  (number_of_test_images, 768)
        y_test:  (number_of_test_images,)
    """

    if not FEATURE_FILE.exists():
        raise FileNotFoundError(
            f"Cannot find {FEATURE_FILE}. "
            "Run `python hcnm_model.py` first so it extracts the "
            "UIUC-Sports ViT features and saves this file."
        )

    with np.load(FEATURE_FILE, allow_pickle=False) as data:
        required = {"X_train", "y_train", "X_test", "y_test"}
        missing = required.difference(data.files)

        if missing:
            raise ValueError(
                "Feature file is missing required arrays: "
                + ", ".join(sorted(missing))
            )

        X_train = np.asarray(data["X_train"], dtype=np.float64)
        y_train = np.asarray(data["y_train"])
        X_test = np.asarray(data["X_test"], dtype=np.float64)
        y_test = np.asarray(data["y_test"])

    if X_train.ndim != 2 or X_test.ndim != 2:
        raise ValueError("Feature arrays must be two-dimensional.")

    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError("Train and test feature dimensions differ.")

    if X_train.shape[1] != 768:
        raise ValueError(
            f"Expected 768-dimensional ViT-B/16 features; "
            f"received {X_train.shape[1]}."
        )

    if len(X_train) != len(y_train):
        raise ValueError("Training features and labels have different lengths.")

    if len(X_test) != len(y_test):
        raise ValueError("Testing features and labels have different lengths.")

    train_classes = set(np.unique(y_train).tolist())
    test_classes = set(np.unique(y_test).tolist())

    if train_classes != test_classes:
        raise ValueError(
            "Train/test class labels differ. "
            f"Train={sorted(train_classes)}, Test={sorted(test_classes)}"
        )

    if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
        raise ValueError("Feature arrays contain NaN or infinite values.")

    print("\nLoaded real UIUC-Sports ViT features")
    print(f"Training features: {X_train.shape}")
    print(f"Testing features:  {X_test.shape}")
    print(f"Classes:           {len(train_classes)}")

    return X_train, y_train, X_test, y_test


# ================================================================
# 3. Evaluation
# ================================================================

def evaluate_classifier(classifier, X_train, y_train, X_test, y_test):
    """Return accuracy, fit time, total prediction time, and ms/sample."""

    start = time.perf_counter()
    classifier.fit(X_train, y_train)
    fit_time_ms = (time.perf_counter() - start) * 1000.0

    start = time.perf_counter()
    predictions = classifier.predict(X_test)
    prediction_time_ms = (time.perf_counter() - start) * 1000.0

    correct = sum(
        prediction == label
        for prediction, label in zip(predictions, y_test)
    )

    accuracy = (correct / len(y_test)) * 100.0
    milliseconds_per_sample = prediction_time_ms / len(y_test)

    return (
        accuracy,
        fit_time_ms,
        prediction_time_ms,
        milliseconds_per_sample,
    )


# ================================================================
# 4. Few-shot benchmark on UIUC-Sports
# ================================================================

def run_comprehensive_benchmark():
    print("=" * 78)
    print("HCNM VS BASELINES: UIUC-SPORTS REAL IMAGE FEATURE BENCHMARK")
    print("=" * 78)

    X_train_all, y_train_all, X_test, y_test = load_uiuc_features()

    episodes = 10
    shots_per_class = 5
    classes = sorted(np.unique(y_train_all).tolist())

    class_indices = {
        class_id: np.where(y_train_all == class_id)[0]
        for class_id in classes
    }

    for class_id, indices in class_indices.items():
        if len(indices) < shots_per_class:
            raise ValueError(
                f"Class {class_id} has only {len(indices)} training "
                f"examples; cannot sample {shots_per_class} shots."
            )

    print("\nExperiment configuration:")
    print(f"  Dataset:                 UIUC-Sports")
    print(f"  Number of classes:       {len(classes)}")
    print(f"  Training shots/class:    {shots_per_class}")
    print(f"  Support samples/episode: {len(classes) * shots_per_class}")
    print(f"  Test images/episode:     {len(y_test)}")
    print(f"  Episodes:                {episodes}")
    print(f"  Feature dimension:       {X_train_all.shape[1]}")
    print("  Test protocol:           Original test split (unchanged)")

    results = {
        "1-NN (Cosine)": {"accuracy": [], "fit_ms": [], "ms_per_sample": []},
        "Prototype (Cosine)": {"accuracy": [], "fit_ms": [], "ms_per_sample": []},
        "Linear Centroid": {"accuracy": [], "fit_ms": [], "ms_per_sample": []},
        "HCNM": {"accuracy": [], "fit_ms": [], "ms_per_sample": []},
    }

    for episode in range(episodes):
        print(f"\nEpisode {episode + 1}/{episodes}")

        rng = np.random.default_rng(1000 + episode)
        support_indices = []

        # Sample five real training feature vectors per class.
        for class_id in classes:
            selected = rng.choice(
                class_indices[class_id],
                size=shots_per_class,
                replace=False,
            )
            support_indices.extend(selected.tolist())

        X_support = X_train_all[support_indices].tolist()
        y_support = y_train_all[support_indices].tolist()

        X_query = X_test.tolist()
        y_query = y_test.tolist()

        classifiers = {
            "1-NN (Cosine)": CosineKNN(),
            "Prototype (Cosine)": ProtoNet(),
            "Linear Centroid": LinearCentroidClassifier(),
            "HCNM": HCNM(
                sigma_init=0.45,
                dt=0.2,
                steps=15,
                adaptive_scale=True,
            ),
        }

        for name, classifier in classifiers.items():
            accuracy, fit_ms, _, ms_per_sample = evaluate_classifier(
                classifier,
                X_support,
                y_support,
                X_query,
                y_query,
            )

            results[name]["accuracy"].append(accuracy)
            results[name]["fit_ms"].append(fit_ms)
            results[name]["ms_per_sample"].append(ms_per_sample)

            print(
                f"  {name:<22} "
                f"Accuracy: {accuracy:6.2f}% | "
                f"Inference: {ms_per_sample:8.3f} ms/image"
            )

    # ============================================================
    # 5. Final results
    # ============================================================

    print("\n" + "=" * 90)
    print("FINAL UIUC-SPORTS BENCHMARK RESULTS")
    print("=" * 90)

    header = (
        f"{'Method':<24} | {'Mean Accuracy':>14} | "
        f"{'Std Dev':>9} | {'Fit (ms)':>10} | "
        f"{'Inference (ms/image)':>20}"
    )
    print(header)
    print("-" * len(header))

    for name, values in results.items():
        accuracies = values["accuracy"]
        fit_times = values["fit_ms"]
        inference_times = values["ms_per_sample"]

        mean_accuracy = float(np.mean(accuracies))
        std_accuracy = float(np.std(accuracies))
        mean_fit = float(np.mean(fit_times))
        mean_inference = float(np.mean(inference_times))

        print(
            f"{name:<24} | "
            f"{mean_accuracy:>13.2f}% | "
            f"{std_accuracy:>8.2f}% | "
            f"{mean_fit:>10.2f} | "
            f"{mean_inference:>20.3f}"
        )

    print("-" * len(header))
    print("\nNotes:")
    print("- Accuracy is averaged across few-shot support-set episodes.")
    print("- Every episode uses the same original UIUC-Sports test split.")
    print("- Inference time is reported per test image.")
    print("- Linear Centroid is a centroid baseline, not a trained SVM.")
    print("- No method is declared the winner unless the measured results support it.")
    print("=" * 90)


if __name__ == "__main__":
    run_comprehensive_benchmark()
