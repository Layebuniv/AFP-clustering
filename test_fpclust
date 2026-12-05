import numpy as np
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from fpclust import FPClust


def test_three_blobs_fixed_k():
    """With K given, every propagation returns exactly 3 clusters,
    and the default (minimax) recovers well-separated blobs."""
    X, y = make_blobs(n_samples=600, centers=3, cluster_std=0.5, random_state=0)

    for prop in ("minimax", "afp", "atfp"):
        labels = FPClust(n_clusters=3, propagation=prop).fit_predict(X)
        assert labels.shape == (len(X),)
        assert len(set(labels) - {-1}) == 3, prop

    labels = FPClust(n_clusters=3).fit_predict(X)
    assert adjusted_rand_score(y, labels) > 0.9
