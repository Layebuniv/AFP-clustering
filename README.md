# Front Propagation Clustering: FPClust, AFP and ATFP

Clustering algorithms based on wavefront propagation dynamics. **FPClust** is the
new unified implementation; **AFP** and **ATFP** are the original algorithms and
remain available as standalone modules and as fronts inside FPClust.

![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## Overview

| Module | Class | Description |
|---|---|---|
| `fpclust.py` | `FPClust` | **New.** AFP (greedy best-first) front by default, with minimax (MST Voronoi) and ATFP fronts as options, automatic K estimation and built-in noise detection. 6 parameters. |
| `afp.py` | `AdaptiveFrontPropagation` | Greedy, speed-modulated propagation from seed points via a priority queue. |
| `atfp.py` | `ArrivalTimeFrontPropagation` | True Dijkstra-style shortest-arrival-time propagation. |

## Installation

```bash
git clone https://github.com/Layebuniv/AFP-clustering.git
cd AFP-clustering
pip install -r requirements.txt
```

No package build is needed: `fpclust.py`, `afp.py` and `atfp.py` can be imported
directly once cloned.

---

## FPClust

### Quick start

```python
from fpclust import FPClust
from sklearn.datasets import make_blobs

X, _ = make_blobs(n_samples=800, centers=3, cluster_std=0.6, random_state=0)

labels = FPClust(n_clusters=3).fit_predict(X)                  # K given (AFP front)
labels = FPClust().fit_predict(X)                              # K estimated (joint rule)
labels = FPClust(n_clusters="tree").fit_predict(X)             # K estimated (AFP tree rule)
labels = FPClust(detect_noise=True).fit_predict(X)             # noise points get label -1
labels = FPClust(propagation="minimax").fit_predict(X)         # minimax (MST Voronoi) front
labels = FPClust(propagation="atfp").fit_predict(X)            # ATFP front
```

The default front is `"greedy"` (AFP), so `FPClust(propagation="afp")` is
equivalent to `FPClust()`.

### Parameters

| Parameter | Values | Meaning |
|---|---|---|
| `n_clusters` | `int >= 1`, `None`/`"auto"`, `"tree"` | `int`: K given. `None`/`"auto"`: K estimated by the joint rule (seeding gap × stability × modularity). `"tree"`: K estimated by the AFP branch-lifetime rule. |
| `n_neighbors` | `int >= 2`, `None` | k of the symmetric k-NN graph. `None` → 10 when K is estimated, 20 when K is given. |
| `detect_noise` | `False`, `True`/`"poisson"`, `"front"` | `False`: every point is clustered. `True`/`"poisson"`: Poisson k-NN-volume test with BH correction. `"front"`: noise rule specific to the chosen propagation. |
| `noise_eps` | `float` in (0, 0.5), `None` | Poisson test only. `None`: minimum k-NN-radius ratio of 2.0. Smaller values are stricter. |
| `propagation` | `"greedy"`/`"afp"` (default), `"minimax"`, `"dijkstra"`/`"atfp"` | Front type. |
| `seed_strategy` | `"minimax_dense"` (default), `"farthest"` | Seed selection. |

### Propagation fronts

All fronts share the same k-NN graph, the same seeds and the same K estimation.
They differ only in how labels spread from the seeds to the remaining points.

| Front | Criterion | Uses edge lengths | Front noise rule (`detect_noise="front"`) |
|---|---|---|---|
| `"greedy"` / `"afp"` (default) | Best-first expansion by decreasing local density (speed) | No | Speed below τ × running front speed, with border protection |
| `"minimax"` | Smallest bottleneck (minimax) distance to a seed, via MST Voronoi | Yes | Robust outlier of (mean k-NN distance)² within the cluster |
| `"dijkstra"` / `"atfp"` | Shortest arrival time, edge cost d(i, j) / speed(j) | Yes | Late arrival-time step, robust within the cluster |

Note: K estimation (joint rule) and seeding still rely on the minimax machinery
whatever front is chosen. Only the final label propagation changes.

### Attributes

`labels_` (−1 = noise), `seeds_`, `n_clusters_`, `noise_mask_`, `k_info_`
(`None` unless K is estimated by the joint rule).

### Relation to AFP / ATFP

| Earlier method | FPClust equivalent |
|---|---|
| AFP (`afp.py`) | `FPClust()` (default) or `FPClust(propagation="afp")` |
| ATFP (`atfp.py`) | `FPClust(propagation="atfp")` |

### Upgrading from 3.0.0

The default `propagation` changed from `"minimax"` to `"greedy"`. Code that
relied on `FPClust()` and needs the previous results must now pass
`propagation="minimax"` explicitly.

### Tests

```bash
pip install pytest
pytest tests/
```

---

## Original algorithms: AFP and ATFP

Both are implemented as standalone modules with multiple seed selection
strategies and speed calculation variants for ablation studies, plus
connectivity-aware seeding and noise resolution.

- **Adaptive Front Propagation (AFP)** (`afp.py`): greedy, speed-modulated propagation from seed points via a priority queue.
- **Arrival Time Front Propagation (ATFP)** (`atfp.py`): true Dijkstra-style shortest-arrival-time propagation.

### Features

- 🎯 **7 seed selection strategies:** Random, Density-Maximin, Density Peaks, Speed-Farthest, K-means++, Crowded-Farthest, Gated (component-size-aware)
- ⚡ **8 speed calculation variants:** from simple density to log-scaled formulations
- 🧹 **Optional noise resolution:** component-size gating + relative-density-gap criterion
- 🔬 **Scikit-learn compatible:** familiar `fit()` and `fit_predict()` API

### Quick start

```python
from afp import AdaptiveFrontPropagation
from atfp import ArrivalTimeFrontPropagation
from sklearn.datasets import make_blobs

X, y_true = make_blobs(n_samples=300, centers=3, random_state=42)

model = AdaptiveFrontPropagation(
    n_clusters=3,
    seed_strategy="gated",
    speed_variant="density",
    k_neighbors=15,
    resolve_unlabeled=True,
    random_state=42
)

labels = model.fit_predict(X)
```

### Common parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `n_clusters` | int | required | Number of clusters to form |
| `k_neighbors` | int | 15 | Number of neighbors for local statistics |
| `seed_strategy` | str | `'gated'` | Seed selection strategy |
| `speed_variant` | str | `'density'` | Speed calculation variant |
| `min_cluster_size` | int | None | Minimum component size for gated seeding / noise resolution |
| `min_cluster_frac` | float | 0.005 | Used to derive `min_cluster_size` when not set explicitly |
| `relative_gap` | float | 0.4 | Density-gap threshold used by noise resolution |
| `resolve_unlabeled` | bool | False | Whether to run the post-propagation noise/straggler resolution pass |
| `random_state` | int | 42 | Random seed for reproducibility |

### Seed selection strategies

| Strategy | Description | Best for |
|---|---|---|
| `random` | Pure random selection | Baseline comparison |
| `density_maximin` | Balanced density + distance | General purpose |
| `density_peaks` | Rodriguez-Laio (2014) method | Well-separated clusters |
| `speed_farthest` | Speed-based farthest point | Recommended default |
| `kmeans_plusplus` | K-means++ probabilistic | Similar to k-means cases |
| `crowded_farthest` | Diversity in crowded regions | Dense, overlapping clusters |
| `gated` | Component-size-gated seeding | Noisy / disconnected data |

### Speed calculation variants

| Variant | Formula | Characteristics |
|---|---|---|
| `density` | ρ | Simple density-based |
| `rho_sigma` | ρ × exp(-σ_norm) | Penalizes high variance |
| `sigmoid_sigma` | ρ × sigmoid(-σ_norm) | Smooth transition |
| `no_normalization` | ρ × exp(-σ) | Raw sigma penalty |
| `quadratic_sigma` | ρ × exp(-σ²_norm) | Stronger penalty |
| `inverse_sigma` | ρ / (σ_norm + 1) | Alternative penalty |
| `sqrt_sigma` | ρ × exp(-√σ_norm) | Weaker penalty |
| `log_density` | log(1+ρ) × exp(-γσ_norm) | Distance-modulated |

### Examples

```python
from afp import AdaptiveFrontPropagation
from atfp import ArrivalTimeFrontPropagation

# AFP with custom parameters
afp = AdaptiveFrontPropagation(
    n_clusters=4,
    seed_strategy="density_peaks",
    speed_variant="sigmoid_sigma",
    k_neighbors=20
)
labels_afp = afp.fit_predict(X)

# ATFP with gated seeding and noise resolution
atfp = ArrivalTimeFrontPropagation(
    n_clusters=4,
    seed_strategy="gated",
    speed_variant="rho_sigma",
    resolve_unlabeled=True
)
labels_atfp = atfp.fit_predict(X)
print(atfp.noise_count_, atfp.unreachable_count_)
```

Comparing configurations:

```python
from sklearn.metrics import adjusted_rand_score

configurations = [
    ("speed_farthest", "density"),
    ("speed_farthest", "rho_sigma"),
    ("density_peaks", "sigmoid_sigma"),
    ("gated", "density"),
]

for seed_strategy, speed_variant in configurations:
    afp = AdaptiveFrontPropagation(
        n_clusters=3,
        seed_strategy=seed_strategy,
        speed_variant=speed_variant
    )
    labels = afp.fit_predict(X)
    score = adjusted_rand_score(y_true, labels)
    print(f"{seed_strategy:20s} | {speed_variant:20s} | ARI: {score:.3f}")
```

### Algorithm details

**AFP** uses a priority queue to propagate cluster labels from seed points based on local speed values. Points with higher speeds propagate their labels more effectively.

1. Compute local density (ρ) and statistics (σ, d_avg) for each point.
2. Calculate propagation speeds using the selected variant.
3. Select seed points using the chosen strategy (optionally gated by connected components).
4. Propagate labels via a priority queue, ordered by speed.
5. Optionally resolve remaining unlabeled points using component-size and relative-density-gap criteria.

**ATFP** uses a Dijkstra-style approach where arrival time determines cluster assignment: the first wavefront to reach a point assigns its cluster label.

1. Compute local density and statistics.
2. Calculate propagation speeds.
3. Select seed points (optionally gated by connected components).
4. Propagate using arrival times: `t_new = t_current + distance / speed`.
5. Optionally resolve remaining unlabeled points as in AFP.

---

## Performance considerations

- **Time complexity:** O(n log n) for priority queue operations
- **Space complexity:** O(n × k) for k-NN graph storage
- **Recommended `k_neighbors`:** 10–20 for most datasets
- **Scalability:** efficient for datasets up to ~100K points

## Citation

If you use this code in your research, please cite:

```bibtex
@software{front_propagation_clustering,
  author = {Abdesslem Layeb},
  title  = {Front Propagation Clustering: FPClust, AFP and ATFP},
  year   = {2026},
  url    = {https://github.com/Layebuniv/AFP-clustering}
}
```

## Contributing

Contributions are welcome! For major changes:

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License; see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Density Peaks method inspired by Rodriguez & Laio (2014)
- K-means++ seeding from Arthur & Vassilvitskii (2007)
- Crowding distance from NSGA-II (Deb et al., 2002)

## Author

**Abdesslem Layeb**, LISIA Laboratory, Faculté NTIC, Université Constantine 2 – Abdelhamid Mehri, Algeria

## Changelog

### Version 3.0.0.post1 (2026-12-13)
- `FPClust`: the default `propagation` is now `"greedy"` (AFP) instead of `"minimax"`; minimax and ATFP remain available as options
- Behaviour change: `FPClust()` results can differ from 3.0.0; pass `propagation="minimax"` to reproduce them

### Version 3.0.0 (2026-12-05)
- Added `FPClust` (`fpclust.py`): unified estimator with minimax core, AFP/ATFP fronts as options, automatic K estimation (joint and tree rules) and Poisson/front noise detection
- Added `requirements.txt` and a test suite (`tests/`)

### Version 2.0.0 (2026-08-27)
- Added `gated` (component-size-aware) seeding strategy
- Added optional noise/straggler resolution pass
- Fixed ATFP propagation loop to be true Dijkstra
- Replaced notebooks with standalone `afp.py` / `atfp.py` modules

### Version 1.0.0 (2025-02-12)
- Initial release
- AFP and ATFP algorithms, 6 seed strategies, 8 speed variants
