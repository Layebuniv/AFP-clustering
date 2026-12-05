"""
Evaluate FPClust on blobs + uniform noise: plot, ARI, AMI and noise F1.

Run from the repo root:
    pip install matplotlib
    python examples/evaluate_fpclust.py

Ground truth: blob points keep their blob id (0, 1, 2); uniform background points are
labelled -1 (noise).
  * ARI / AMI : computed on all points, noise (-1) counted as one extra group.
  * Noise F1  : binary detection score, positive class = "is noise".
Note: some uniform points fall inside the blobs and cannot be told apart from blob points,
so a noise F1 of 1.0 is not reachable.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")                      # no display needed (Colab, servers)
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             f1_score, precision_score, recall_score)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fpclust import FPClust  # noqa: E402


def make_data(seed=0, n_blob=800, n_noise=200):
    rng = np.random.default_rng(seed)
    Xb, yb = make_blobs(n_samples=n_blob, centers=3, cluster_std=0.6, random_state=seed)
    lo, hi = Xb.min(0) - 2, Xb.max(0) + 2
    Xn = rng.uniform(lo, hi, size=(n_noise, 2))
    X = np.vstack([Xb, Xn])
    y = np.concatenate([yb, -np.ones(n_noise, dtype=int)])
    return X, y


def scores(y_true, labels):
    is_noise_true, is_noise_pred = y_true == -1, labels == -1
    return dict(
        ARI=adjusted_rand_score(y_true, labels),
        AMI=adjusted_mutual_info_score(y_true, labels),
        F1_noise=f1_score(is_noise_true, is_noise_pred, zero_division=0),
        P_noise=precision_score(is_noise_true, is_noise_pred, zero_division=0),
        R_noise=recall_score(is_noise_true, is_noise_pred, zero_division=0),
        n_noise=int(is_noise_pred.sum()),
    )


def draw(ax, X, labels, title):
    cmap = plt.get_cmap("tab10")
    noise = labels == -1
    for c in np.unique(labels[~noise]):
        m = labels == c
        ax.scatter(X[m, 0], X[m, 1], s=8, color=cmap(int(c) % 10))
    ax.scatter(X[noise, 0], X[noise, 1], s=14, marker="x", color="black",
               linewidths=0.8, label="noise")
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    X, y = make_data()

    configs = [                                   # (n_clusters, propagation, detect_noise)
        (3, "minimax", "poisson"),
        (3, "minimax", "front"),
        (3, "afp", "poisson"),
        (3, "afp", "front"),
        (3, "atfp", "poisson"),
        (3, "atfp", "front"),
        (None, "minimax", "poisson"),             # K estimated automatically
    ]

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.ravel()
    draw(axes[0], X, y, "Ground truth (black x = uniform noise)")

    header = f"{'K':>5} {'front':8s} {'noise':8s} | {'ARI':>6} {'AMI':>6} " \
             f"{'F1n':>6} {'Pn':>6} {'Rn':>6} | clusters  noise_pts"
    print(header)
    print("-" * len(header))
    for ax, (nc, prop, noise) in zip(axes[1:], configs):
        model = FPClust(n_clusters=nc, propagation=prop, detect_noise=noise)
        labels = model.fit_predict(X)
        s = scores(y, labels)
        print(f"{nc!s:>5} {prop:8s} {noise:8s} | {s['ARI']:6.3f} {s['AMI']:6.3f} "
              f"{s['F1_noise']:6.3f} {s['P_noise']:6.3f} {s['R_noise']:6.3f} | "
              f"{model.n_clusters_:8d}  {s['n_noise']:9d}")
        draw(ax, X, labels,
             f"K={nc}, {prop}, noise={noise}\n"
             f"ARI={s['ARI']:.3f}  AMI={s['AMI']:.3f}  F1(noise)={s['F1_noise']:.3f}")

    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fpclust_evaluation.png")
    fig.savefig(out, dpi=150)
    print(f"\nFigure saved to {out}")


if __name__ == "__main__":
    main()
