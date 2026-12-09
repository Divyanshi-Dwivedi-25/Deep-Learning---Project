#!/usr/bin/env python3
"""
Hierarchical Cognitive Neural Model (HCNM)
===========================================
Faithful implementation of:
"HCNM: Hierarchical cognitive neural model for small-sample image classification"
Expert Systems With Applications 276 (2025) 126904
Authors: Dequan Jin, Ruoge Li, Nan Xiang, Di Zhao, Xuanlu Xiang, Shihui Ying

Key Architectural Mechanisms:
1. Difference of Gaussians (DoG) Lateral Interaction Kernel (Mexican-Hat) (Eq. 4).
2. Exponential Activation Function theta(u) (Eq. 5).
3. Saturated Monotonic Response Function vartheta(u) (Eq. 6).
4. V4 Dynamic Neural Field with Lateral Feedback (Eq. 23).
5. IT Category Neural Field with Synaptic Coupling (Eq. 24).
6. Representative Point Neurons (RPNs) by Visual Clustering (Algorithm 1).
7. Cognitive Scale Adaptation Algorithm (Algorithm 2).
"""

import math
import random
import time

import os
import numpy as np
import torch

from torchvision import datasets
from torch.utils.data import DataLoader
from torchvision.models import vit_b_16, ViT_B_16_Weights

def dot(v1, v2):
    return sum(a * b for a, b in zip(v1, v2))

def norm(v):
    return math.sqrt(sum(a * a for a in v))

def normalize(v):
    mag = norm(v)
    if mag == 0:
        return [0.0] * len(v)
    return [a / mag for a in v]

def cosine_distance(v1, v2):
    """
    Paper Section 3.2: d(x_i, x_k) is Cosine distance = 1 - cosine_similarity.
    Range: [0.0, 2.0]
    """
    n1 = norm(v1)
    n2 = norm(v2)
    if n1 == 0 or n2 == 0:
        return 1.0
    sim = dot(v1, v2) / (n1 * n2)
    sim = max(-1.0, min(1.0, sim))
    return 1.0 - sim

def theta(u):
    """Eq. 5: theta(u) = 1 - exp(-u) if u > 0 else 0"""
    if u > 0:
        return 1.0 - math.exp(-min(u, 50.0))
    return 0.0

def vartheta(u):
    """Eq. 6: vartheta(u) = 1 - exp(-u) if u > 0 else -1 + exp(u)"""
    if u > 0:
        return 1.0 - math.exp(-min(u, 50.0))
    else:
        return -1.0 + math.exp(max(u, -50.0))

def dog_kernel(dist, sigma1):
    """
    Eq. 4: Difference of Gaussians (DoG) Mexican-Hat kernel
    sigma2 = 3 * sigma1
    A = 1 / (sqrt(2*pi)*sigma1), B = 1 / (sqrt(2*pi)*sigma2)
    """
    if sigma1 <= 1e-5:
        return 1.0 if dist < 1e-5 else 0.0
    sigma2 = 3.0 * sigma1
    A = 1.0 / (math.sqrt(2.0 * math.pi) * sigma1)
    B = 1.0 / (math.sqrt(2.0 * math.pi) * sigma2)
    
    exc = A * math.exp(-(dist * dist) / (2.0 * sigma1 * sigma1))
    inh = B * math.exp(-(dist * dist) / (2.0 * sigma2 * sigma2))
    return exc - inh


class HCNM:
    """
    Hierarchical Cognitive Neural Model for Small-Sample Learning.
    """
    def __init__(self, sigma_init=0.5, h_u=0.1, h_v=0.2, dt=0.2, steps=15, lambda_scale=0.5, adaptive_scale=True):
        self.sigma_init = sigma_init
        self.h_u = h_u
        self.h_v = h_v
        self.dt = dt
        self.steps = steps
        self.lambda_scale = lambda_scale
        self.adaptive_scale = adaptive_scale
        
        self.rpns = []           # Representative Point Neurons in V4
        self.rpn_labels = []     # Class labels for each RPN
        self.it_prototypes = []  # z_j positions in IT (Eq. 8)
        self.classes = []

    def fit(self, X_train, y_train):
        """
        Train HCNM (Section 4.4):
        1. Select RPNs using visual clustering.
        2. Form IT category prototype positions z_j (Eq. 8).
        3. Build synaptic connections W_ji from V4 RPNs to IT category neurons.
        """
        self.classes = sorted(list(set(y_train)))
        
        # 1. RPN Selection (Clustering samples per class)
        self.rpns = []
        self.rpn_labels = []
        for c in self.classes:
            class_pts = [normalize(x) for x, y in zip(X_train, y_train) if y == c]
            clusters = self._cluster_class(class_pts)
            for cl in clusters:
                dim = len(cl[0])
                center = [0.0] * dim
                for pt in cl:
                    for d in range(dim):
                        center[d] += pt[d]
                center = normalize([v / len(cl) for v in center])
                self.rpns.append(center)
                self.rpn_labels.append(c)

        # 2. IT category prototypes z_j (Eq. 8: class centroid)
        self.it_prototypes = []
        for c in self.classes:
            class_pts = [x for x, y in zip(X_train, y_train) if y == c]
            dim = len(class_pts[0])
            centroid = [0.0] * dim
            for pt in class_pts:
                for d in range(dim):
                    centroid[d] += pt[d]
            self.it_prototypes.append(normalize([v / len(class_pts) for v in centroid]))

        # Automatically adapt initial sigma to average intra-class vs inter-class distance
        dists = []
        for i in range(len(self.rpns)):
            for j in range(i + 1, len(self.rpns)):
                dists.append(cosine_distance(self.rpns[i], self.rpns[j]))
        if dists:
            median_dist = sorted(dists)[len(dists) // 2]
            self.sigma_init = max(0.2, min(1.2, median_dist * 0.75))

        return self

    def _cluster_class(self, pts, max_dist=0.35):
        clusters = []
        visited = [False] * len(pts)
        for i in range(len(pts)):
            if visited[i]:
                continue
            cur_cluster = [pts[i]]
            visited[i] = True
            for j in range(i + 1, len(pts)):
                if not visited[j] and cosine_distance(pts[i], pts[j]) <= max_dist:
                    cur_cluster.append(pts[j])
                    visited[j] = True
            clusters.append(cur_cluster)
        return clusters

    def _simulate(self, query_vec, sigma):
        """
        Solves coupled V4 and IT neural field equations (Eq. 23 & 24)
        for a given interaction scale sigma. Returns the IT activation vector v.
        """
        m0 = len(self.rpns)
        K = len(self.classes)
        all_v4 = self.rpns + [query_vec]
        M = m0 + 1

        # V4 lateral interaction kernel matrix (Eq. 4)
        W_v4 = [[dog_kernel(cosine_distance(all_v4[i], all_v4[j]), sigma) for j in range(M)] for i in range(M)]

        # IT lateral interaction kernel matrix (Eq. 9)
        W_it = [[dog_kernel(cosine_distance(self.it_prototypes[i], self.it_prototypes[j]), sigma) for j in range(K)] for i in range(K)]

        # Synaptic connection weight W_ji (Eq. 12)
        W_v4_to_it = [[1.0 if self.rpn_labels[i] == self.classes[j] else 0.0 for i in range(m0)] for j in range(K)]

        # Initial activation states
        u = [0.0] * M
        v = [0.0] * K

        # External stimulus s_u: Query neuron receives external input = 1.0 (Eq. 23)
        s_u = [0.0] * m0 + [1.0]

        for _ in range(self.steps):
            th_u = [theta(x) for x in u]
            th_v = [theta(x) for x in v]

            # 1. Update V4 field (Eq. 23)
            new_u = [0.0] * M
            for i in range(M):
                stim = sum(W_v4[i][k] * th_u[k] for k in range(M))
                du = vartheta(stim) - u[i] - self.h_u + s_u[i]
                new_u[i] = u[i] + self.dt * du

            # 2. Update IT field (Eq. 24)
            new_v = [0.0] * K
            for j in range(K):
                it_lat = sum(W_it[j][k] * th_v[k] for k in range(K))
                feedforward = sum(W_v4_to_it[j][i] * th_u[i] for i in range(m0))
                dv = vartheta(it_lat) - v[j] + theta(feedforward) - self.h_v
                new_v[j] = v[j] + self.dt * dv

            u = new_u
            v = new_v

        return v

    def predict_one(self, x_query):
        """
        Predict single query using Algorithm 2: Cognitive Scale Adaptation.
        Adapts scale sigma until an IT neuron fires, or falls back to nearest prototype.
        """
        query_norm = normalize(x_query)

        if not self.adaptive_scale:
            v = self._simulate(query_norm, self.sigma_init)
            # If all activations are quiescent (<= 0), fallback to minimum distance
            if max(v) <= 0.0:
                dists = [cosine_distance(query_norm, proto) for proto in self.it_prototypes]
                best_idx = dists.index(min(dists))
            else:
                best_idx = v.index(max(v))
            return self.classes[best_idx], v

        sigma1 = self.sigma_init
        sigma_L = 0.2
        sigma_U = 1.5
        lam = self.lambda_scale

        max_iter = 6
        it_activations = []

        for _ in range(max_iter):
            v = self._simulate(query_norm, sigma1)
            it_activations = v
            pos_neurons = [j for j, val in enumerate(v) if val > 0.0]
            n0 = len(pos_neurons)

            if n0 == 1:
                return self.classes[pos_neurons[0]], v

            # Algorithm 2 adaptation rules:
            if n0 == 0:
                # Scale too tight (no activation reached IT) -> expand
                sigma_L = sigma1
                sigma_U = max(sigma_U, (1.0 / lam) * sigma1)
                sigma1 = sigma_L + lam * (sigma_U - sigma_L)
            else:
                # Scale too broad (multiple activations reached IT) -> shrink
                sigma_U = sigma1
                sigma_L = min(sigma_L, (1.0 / lam) * sigma1)
                sigma1 = sigma_U - lam * (sigma_U - sigma_L)

        # Fallback: if positive activations exist, pick max; else pick closest prototype
        if max(it_activations) > 0.0:
            best_idx = it_activations.index(max(it_activations))
        else:
            dists = [cosine_distance(query_norm, proto) for proto in self.it_prototypes]
            best_idx = dists.index(min(dists))
            
        return self.classes[best_idx], it_activations

    def predict(self, X_test):
        return [self.predict_one(x)[0] for x in X_test]


# =====================================================================
# Synthetic Few-Shot Task Generator & Accuracy Verification
# =====================================================================

def make_few_shot_dataset(n_classes=5, n_train_per_class=5, n_test_per_class=10, dim=64, noise=0.15, seed=42):
    random.seed(seed)
    
    class_centers = []
    for c in range(n_classes):
        vec = [random.gauss(0, 1) for _ in range(dim)]
        class_centers.append(normalize(vec))

    X_train, y_train = [], []
    for c, center in enumerate(class_centers):
        for _ in range(n_train_per_class):
            sample = [val + random.gauss(0, noise) for val in center]
            X_train.append(normalize(sample))
            y_train.append(c)

    X_test, y_test = [], []
    for c, center in enumerate(class_centers):
        for _ in range(n_test_per_class):
            sample = [val + random.gauss(0, noise) for val in center]
            X_test.append(normalize(sample))
            y_test.append(c)

    return X_train, y_train, X_test, y_test



if __name__ == "__main__":

    DATA_DIR = "UIUC-Sports"
    BATCH_SIZE = 16
    SHOTS_PER_CLASS = 5
    EPISODES = 10

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    # Load actual images
    weights = ViT_B_16_Weights.DEFAULT
    transform = weights.transforms()

    train_dataset = datasets.ImageFolder(
        os.path.join(DATA_DIR, "train"),
        transform=transform
    )

    test_dataset = datasets.ImageFolder(
        os.path.join(DATA_DIR, "test"),
        transform=transform
    )

    assert train_dataset.classes == test_dataset.classes

    print("Classes:", train_dataset.classes)
    print("Training images:", len(train_dataset))
    print("Testing images:", len(test_dataset))

    # Load pretrained ViT
    vit = vit_b_16(weights=weights)
    vit.heads = torch.nn.Identity()
    vit = vit.to(device)
    vit.eval()

    # Extract image features
    def extract_features(dataset):

        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0
        )

        features, labels = [], []

        with torch.inference_mode():
            for images, targets in loader:
                images = images.to(device)
                output = vit(images)

                features.append(output.cpu().numpy())
                labels.append(targets.numpy())

        return (
            np.concatenate(features),
            np.concatenate(labels)
        )

    print("\nExtracting training features...")
    X_train_all, y_train_all = extract_features(train_dataset)

    print("Extracting testing features...")
    X_test, y_test = extract_features(test_dataset)

    print("Train feature shape:", X_train_all.shape)
    print("Test feature shape:", X_test.shape)

    # Run few-shot experiments using real training images
    class_indices = {
        c: np.where(y_train_all == c)[0]
        for c in np.unique(y_train_all)
    }

    accuracies = []

    for episode in range(EPISODES):

        rng = np.random.default_rng(42 + episode)
        selected = []

        for c in sorted(class_indices):
            selected.extend(
                rng.choice(
                    class_indices[c],
                    SHOTS_PER_CLASS,
                    replace=False
                ).tolist()
            )

        X_train = X_train_all[selected]
        y_train = y_train_all[selected]

        # Existing HCNM implementation
        model = HCNM(
            sigma_init=0.45,
            dt=0.2,
            steps=15,
            adaptive_scale=True
        )

        model.fit(X_train.tolist(), y_train.tolist())

        predictions = model.predict(X_test.tolist())

        accuracy = np.mean(
            np.asarray(predictions) == y_test
        ) * 100

        accuracies.append(accuracy)

        print(
            f"Episode {episode + 1}: "
            f"Accuracy = {accuracy:.2f}%"
        )

    print("\nFINAL RESULTS")
    print("Mean accuracy:", np.mean(accuracies))
    print("Standard deviation:", np.std(accuracies))

