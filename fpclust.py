"""
FPClust - Front Propagation clustering (AFP core, minimax/ATFP fronts as options).
Layeb, A. Front Propagation-Based Clustering: a density-driven graph framework. J Supercomput 82, 820 (2026). https://doi.org/10.1007/s11227-026-08861-3
Parameters (6 in total, everything else is built in)
----------------------------------------------------
n_clusters    : int >= 1 | None | "auto" | "tree"
                int          -> K given
                None/"auto"  -> K estimated by the joint rule (seeding gap x stability
                                x modularity, margin rule)
                "tree"       -> K estimated by the AFP rule (branch lifetimes in the
                                mutual-reachability single-linkage tree)
n_neighbors   : int >= 2 | None
                k of the symmetric kNN graph.
                None -> 10 when K is estimated, 20 when K is given
detect_noise  : False | True | "poisson" | "front"
                False (default): every point gets a cluster
                True / "poisson": Poisson k-NN-volume test + BH (same for all fronts).
                                  True is an alias of "poisson".
                "front": noise rule specific to the propagation
                    greedy   (AFP)  : speed below tau x running front speed, with
                                      border protection (>= 70 % neighbours inside)
                    dijkstra (ATFP) : arrival-time step is a robust outlier of its cluster
                    minimax         : same robust rule on (mean k-NN distance)^2
                    (dropped if more than half of the points would be discarded)
                Noise points get the label -1.
noise_eps     : float in (0, 0.5) | None
                Used by "poisson" only.
                None (default): fixed minimum k-NN-radius ratio of 2.0
                float: target fraction trimmed on a clean Gaussian cluster
                       (smaller = stricter; 0.08 -> ratio ~2.5)
propagation   : 'greedy' / 'afp' (default, density-ordered best-first) | 'minimax'
                (MST Voronoi) | 'dijkstra' / 'atfp'
seed_strategy : 'minimax_dense' (default) | 'farthest'

Attributes: labels_ (-1 = noise), seeds_, n_clusters_, noise_mask_,
            k_info_ (None unless joint auto-K)

The Poisson noise test always uses k = 20 neighbours (capped at n - 1), whatever
n_neighbors is, so the noise result does not depend on the graph density used for K.

Small-cluster rule: with detect_noise="poisson" and an estimated K (None / "auto" /
"tree"), every cluster with fewer than 20 points is flagged as noise as a whole. An
over-estimated K lets sparse noise form its own small clusters, which the per-point
Poisson test never examines (clusters smaller than 2k are not tested). With K given
the rule is off, so the requested number of clusters is kept.
"""
import heapq

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import (breadth_first_order, connected_components, dijkstra,
                                  minimum_spanning_tree)
from scipy.spatial import cKDTree
from scipy.stats import chi2, gamma
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.validation import check_array

_EPS = 1e-12
_K_AUTO, _K_FIXED = 10, 20  # default n_neighbors when K is estimated / given
_K_NOISE = 20               # k of the Poisson noise test, independent of the graph k
_RHO_Q = 0.3                # points below this density quantile never seed
_MAX_K = 60
_K_STAB = (10, 15, 20)      # graphs used to judge stability of a candidate K
_MIN_CLUSTER_FRAC = 0.005   # components / clusters smaller than this fraction of n
_CHUNK = 1_000_000          # edges per chunk when computing edge lengths (dijkstra)

# ---- joint auto-K: capped gap x stability^3 x modularity, then margin rule
_N_CAND = 10
_GAP_CAP = float(np.log(3.0))
_K_MARGIN = 0.5

# ---- tree auto-K (AFP rule)
_PERSISTENCE = 1.2          # merge height / birth height ratio of a cluster
_AUTO_MIN_FRAC = 0.03       # minimum branch mass, fraction of n

# ---- Poisson noise test
_NOISE_ALPHA = 1e-6         # BH level
_NOISE_MIN_RATIO = 2.0      # floor of the effect-size guard (default when noise_eps=None)
_CLUSTER_CAP = 0.3          # max fraction of a cluster flagged as noise

# ---- front-specific noise (AFP / ATFP / minimax)
_TAU = 0.5                  # AFP: acceptance ratio on speed
_ATTACH_FRAC = 0.7          # AFP: neighbours needed for a border point
_PRIOR_W = 5.0              # AFP: pseudo-count of the seed-neighbourhood prior
_Z = 2.5                    # ATFP/minimax: robust z-score threshold on log(step)
_MAD_FLOOR = 0.10           # ATFP/minimax: minimum robust scale of log(step)
_MAX_NOISE_FRAC = 0.5       # safety valve

_PROPAGATIONS = ("minimax", "greedy", "dijkstra")
_SEED_STRATEGIES = ("minimax_dense", "farthest")


def _is_int(v):
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def _knn(X, k):
    n = len(X)
    d, idx = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    is_self = idx == np.arange(n)[:, None]
    is_self[~is_self.any(axis=1), -1] = True
    keep = ~is_self
    return d[keep].reshape(n, k), idx[keep].reshape(n, k)


def _bottleneck(Ts, s, big):
    n = Ts.shape[0]
    order, pred = breadth_first_order(Ts, int(s), directed=False, return_predecessors=True)
    ch = order[1:]
    B = [big] * n
    B[int(s)] = 0.0
    if len(ch):
        p = pred[ch]
        ew = np.asarray(Ts[p, ch]).ravel().tolist()
        for v, pp, e in zip(ch.tolist(), p.tolist(), ew):
            bp = B[pp]
            B[v] = bp if bp > e else e
    return np.asarray(B)


def _find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _voronoi(T, seeds, n):
    """Minimum spanning forest rooted at the seeds == argmin_s minimax distance."""
    parent = list(range(n))
    lab = [-1] * n
    for c, s in enumerate(seeds):
        lab[s] = c
    for e in np.argsort(T.data, kind="stable"):
        ru, rv = _find(parent, int(T.row[e])), _find(parent, int(T.col[e]))
        if ru == rv:
            continue
        lu, lv = lab[ru], lab[rv]
        if lu >= 0 and lv >= 0:
            continue
        parent[ru] = rv
        lab[rv] = max(lu, lv)
    return np.array([lab[_find(parent, i)] for i in range(n)], dtype=int)


def _fill_nearest(X, labels, exclude=None):
    """Give every unlabeled point (except ``exclude``) the label of its nearest labeled point."""
    free = labels < 0
    if exclude is not None:
        free &= ~exclude
    free, ref = np.where(free)[0], np.where(labels >= 0)[0]
    if len(free) and len(ref):
        labels = labels.copy()
        labels[free] = labels[ref[cKDTree(X[ref]).query(X[free])[1]]]
    return labels


def _modularity(S, labels):
    m2 = float(S.sum())
    if m2 <= 0:
        return 0.0
    deg = np.asarray(S.sum(axis=1)).ravel()
    r, c = S.nonzero()
    q = float(S.data[labels[r] == labels[c]].sum()) / m2
    return q - float(np.sum((np.bincount(labels, weights=deg) / m2) ** 2))


# ---------------------------------------------------------------- auto-K (tree / AFP rule)
def _estimate_k_tree(d, idx):
    """K from branch lifetimes in the mutual-reachability single-linkage tree.
    A branch is born at m = max(2, 3 % of n) points, dies when it merges at height h,
    and counts as a cluster if h / birth >= 1.2."""
    n, k = idx.shape
    m = max(2, int(_AUTO_MIN_FRAC * n))
    core = d.mean(axis=1)
    r = np.repeat(np.arange(n), k)
    c = idx.ravel()
    w = np.maximum(d.ravel(), np.maximum(core[r], core[c])) + 1e-12
    G = csr_matrix((w, (r, c)), shape=(n, n))
    T = minimum_spanning_tree(G.maximum(G.T)).tocoo()
    o = np.argsort(T.data, kind="stable")
    rows, cols, heights = T.row[o].tolist(), T.col[o].tolist(), T.data[o].tolist()

    parent = list(range(n))
    size = [1] * n
    birth = [None] * n
    nleaf = [0] * n

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for a, b, h in zip(rows, cols, heights):
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        leaves = []
        for x in (ra, rb):
            if nleaf[x] > 0:
                leaves.append(nleaf[x])
            elif size[x] >= m and birth[x] is not None and h / birth[x] >= _PERSISTENCE:
                leaves.append(1)
            else:
                leaves.append(0)
        new_size = size[ra] + size[rb]
        if leaves[0] and leaves[1]:
            nl, bd = leaves[0] + leaves[1], h
        elif leaves[0] or leaves[1]:
            keep = ra if leaves[0] else rb
            nl, bd = nleaf[keep], birth[keep]
        else:
            nl = 0
            if birth[ra] is not None and birth[rb] is not None:
                bd = h
            elif birth[ra] is not None or birth[rb] is not None:
                bd = birth[ra] if birth[ra] is not None else birth[rb]
            else:
                bd = h if new_size >= m else None
        if size[ra] < size[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        size[ra], birth[ra], nleaf[ra] = new_size, bd, nl

    K = sum(max(1, nleaf[x]) for x in {find(i) for i in range(n)} if size[x] >= m)
    return int(min(max(1, K), n))


# ---------------------------------------------------------------- Poisson noise
def _intrinsic_dim(d, ambient):
    """Levina-Bickel MLE, pooled by averaging the inverse estimates."""
    if d.shape[1] < 3:
        return float(ambient)
    pos = d[:, :-1] > 0
    ok = (d[:, -1] > 0) & (pos.sum(axis=1) >= 2)
    if not ok.any():
        return float(ambient)
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.where(pos, np.log(d[:, -1:] / np.where(pos, d[:, :-1], 1.0)), 0.0)
    inv_m = logs[ok].sum(axis=1) / pos[ok].sum(axis=1)
    return float(np.clip(1.0 / max(inv_m.mean(), 1e-12), 1.0, ambient))


def _min_ratio(m, eps):
    """Smallest k-NN-radius ratio that trims at most a fraction eps of a clean Gaussian
    cluster: ratio = exp((z^2 - z^2_med) / (2m)) with z^2 ~ chi2_m.  None -> fixed 2.0."""
    if eps is None:
        return _NOISE_MIN_RATIO
    m = max(float(m), 1.0)
    delta = chi2.ppf(1.0 - eps, m) - chi2.ppf(0.5, m)
    return max(_NOISE_MIN_RATIO, float(np.exp(delta / (2.0 * m))))


def _noise_mask(d, labels, k, m, eps, min_size=0):
    """Per-cluster Poisson k-NN-volume test + BH, effect-size guard, per-cluster cap.
    Clusters smaller than 2k are not tested point by point.
    min_size: clusters with fewer points are flagged as noise as a whole (used when K is
    estimated: an over-estimated K lets sparse noise form its own small clusters)."""
    n = len(labels)
    rk = d[:, k - 1]
    g_med = float(gamma.ppf(0.5, k))
    r_min = _min_ratio(m, eps)
    p, rat, tested = np.ones(n), np.zeros(n), np.zeros(n, bool)
    ids = np.unique(labels[labels >= 0])
    for c in ids:
        mem = np.where(labels == c)[0]
        if len(mem) < 2 * k:
            continue
        ref = np.median(rk[mem])
        if ref <= 0:
            continue
        ratio = rk[mem] / ref
        rat[mem] = ratio
        p[mem] = gamma.sf(ratio ** m * g_med, k)
        tested[mem] = ratio >= r_min
    cand = np.where(tested)[0]
    mask = np.zeros(n, bool)
    if len(cand):
        order = cand[np.argsort(p[cand])]
        thr = _NOISE_ALPHA * np.arange(1, len(order) + 1) / len(order)
        below = p[order] <= thr
        if below.any():
            mask[order[: np.where(below)[0][-1] + 1]] = True
    for c in ids:                                        # per-cluster cap
        mem = np.where((labels == c) & mask)[0]
        allowed = int(_CLUSTER_CAP * np.sum(labels == c))
        if len(mem) > allowed:
            mask[mem[np.argsort(-rat[mem])[allowed:]]] = False
    if min_size > 0:                                     # small-cluster rule
        sizes = np.array([np.sum(labels == c) for c in ids])
        mask |= np.isin(labels, ids[sizes < min_size])
    return mask


# ---------------------------------------------------------------- seeding / fronts
def _components(S, n):
    n_comp, labels = connected_components(S, directed=False)
    sizes = np.bincount(labels, minlength=n_comp)
    return {"n": n_comp, "labels": labels, "sizes": sizes,
            "min_size": max(2, int(_MIN_CLUSTER_FRAC * n))}


def _farthest(X, speeds, pool, n_seeds, anchors=()):
    """Speed-farthest seeding: score(i) = speed(i) * d(i, seeds)^1.5."""
    pool = np.asarray(pool, dtype=np.intp)
    if len(pool) <= n_seeds:
        return pool.tolist()
    Xp, sp = X[pool], speeds[pool]
    taken = np.zeros(len(pool), dtype=bool)
    mind = np.full(len(pool), np.inf)

    def dist(x):
        dd = Xp - x
        return np.sqrt(np.einsum("ij,ij->i", dd, dd))
    for a in anchors:
        np.minimum(mind, dist(X[a]), out=mind)
    chosen = []
    for _ in range(n_seeds):
        if not chosen and len(anchors) == 0:
            j = int(np.argmax(sp))
        else:
            score = sp * mind ** 1.5
            score[taken] = -np.inf
            j = int(np.argmax(score))
        taken[j] = True
        chosen.append(j)
        np.minimum(mind, dist(Xp[j]), out=mind)
    return pool[chosen].tolist()


def _seeds_farthest(X, speeds, comp, K):
    """One seed (densest point) per large component, completed by speed-farthest seeds."""
    n = len(X)
    if comp["n"] == 1:
        return _farthest(X, speeds, np.arange(n), K)
    sizes, lab = comp["sizes"], comp["labels"]
    order = np.argsort(lab, kind="stable")                 # members of each component
    bounds = np.searchsorted(lab[order], np.arange(comp["n"] + 1))

    def best_of(c):
        m = order[bounds[c]:bounds[c + 1]]
        return int(m[np.argmax(speeds[m])])
    eligible = np.flatnonzero(sizes >= comp["min_size"])
    if len(eligible) >= K:
        top = eligible[np.argsort(-sizes[eligible], kind="stable")[:K]]
        return [best_of(c) for c in top]
    seeds = [best_of(c) for c in eligible]
    remaining = K - len(seeds)
    if remaining > 0 and len(eligible) > 0:
        pool = np.flatnonzero(np.isin(lab, eligible))
        pool = pool[~np.isin(pool, seeds)]
        seeds += _farthest(X, speeds, pool, remaining, anchors=list(seeds))
    remaining = K - len(seeds)
    if remaining > 0:
        pool = np.setdiff1d(np.arange(n), seeds)
        seeds += _farthest(X, speeds, pool, remaining, anchors=list(seeds))
    return seeds


def _afp(A, speeds, seeds, tau=None):
    """AFP (greedy): best-first expansion by decreasing speed.

    With ``tau`` (front noise rule) each front keeps a running mean of log-speed ``ref``,
    initialised from the median log-speed of its seed's neighbourhood (weight _PRIOR_W).
    A candidate j is accepted if log v_j >= ref + log(tau); accepted if
    ref + log(tau/2) <= log v_j < ref + log(tau) and >= _ATTACH_FRAC of its neighbours
    already carry the label; otherwise left at -1.
    Returns (labels, rejected) ; rejected is None without tau."""
    n = A.shape[0]
    indptr, indices = A.indptr.tolist(), A.indices.tolist()
    neg_speed = (-speeds).tolist()
    labels = [-1] * n
    heap = []
    for cid, s in enumerate(seeds):
        labels[s] = cid
        heap.append((neg_speed[s], s))
    heapq.heapify(heap)
    pop, push = heapq.heappop, heapq.heappush

    if tau is None:
        while heap:
            _, i = pop(heap)
            cid = labels[i]
            for p in range(indptr[i], indptr[i + 1]):
                j = indices[p]
                if labels[j] < 0:
                    labels[j] = cid
                    push(heap, (neg_speed[j], j))
        return np.asarray(labels, dtype=np.intp), None

    log_hi, log_lo = np.log(tau), np.log(tau / 2.0)
    lsp = np.log(speeds + 1e-9)
    lsp_l = lsp.tolist()
    lsum, lcnt = [], []
    for s in seeds:
        nb = A.indices[A.indptr[s]:A.indptr[s + 1]]
        ref0 = float(np.median(np.append(lsp[nb], lsp[s]))) if len(nb) else lsp_l[s]
        lsum.append(ref0 * _PRIOR_W + lsp_l[s])
        lcnt.append(_PRIOR_W + 1.0)
    rejected = [False] * n

    while heap:
        _, i = pop(heap)
        cid = labels[i]
        for p in range(indptr[i], indptr[i + 1]):
            j = indices[p]
            if labels[j] >= 0:
                continue
            lj = lsp_l[j]
            ref = lsum[cid] / lcnt[cid]
            accept = lj >= ref + log_hi
            if not accept and lj >= ref + log_lo:
                lo, hi = indptr[j], indptr[j + 1]
                if hi > lo:
                    same = sum(1 for q in range(lo, hi) if labels[indices[q]] == cid)
                    accept = same >= _ATTACH_FRAC * (hi - lo)
            if accept:
                labels[j] = cid
                lsum[cid] += lj
                lcnt[cid] += 1.0
                push(heap, (neg_speed[j], j))
            else:
                rejected[j] = True

    labels = np.asarray(labels, dtype=np.intp)
    return labels, np.asarray(rejected, dtype=bool) & (labels < 0)


def _atfp(X, A, speeds, seeds):
    """ATFP (dijkstra): multi-source arrival time, edge cost d(i, j) / v_j.
    Returns labels and the local step dist[j] - dist[pred[j]] (NaN for seeds/unreachable)."""
    n = A.shape[0]
    coo = A.tocoo()
    r, c = coo.row, coo.col
    w = np.empty(len(r))
    for s in range(0, len(r), _CHUNK):
        dd = X[r[s:s + _CHUNK]] - X[c[s:s + _CHUNK]]
        w[s:s + _CHUNK] = np.sqrt(np.einsum("ij,ij->i", dd, dd))
    w = w / (speeds[c] + 1e-9) + 1e-12
    G = csr_matrix((w, (r, c)), shape=(n, n))
    seeds_arr = np.asarray(seeds, dtype=np.intp)
    dist, pred, src = dijkstra(G, directed=True, indices=seeds_arr, min_only=True,
                               return_predecessors=True)
    lut = np.full(n, -1, dtype=np.intp)
    lut[seeds_arr] = np.arange(len(seeds_arr))
    labels = np.full(n, -1, dtype=np.intp)
    ok = np.isfinite(dist)
    labels[ok] = lut[src[ok]]
    step = np.full(n, np.nan)
    has = ok & (pred >= 0)
    step[has] = dist[has] - dist[pred[has]]
    return labels, step


def _step_noise(labels, step, n_seeds):
    """Late-arrival rule: log(step) > median + _Z * 1.4826 * MAD, per cluster."""
    n = len(labels)
    bad = np.zeros(n, dtype=bool)
    idx = np.flatnonzero(np.isfinite(step) & (labels >= 0))
    if idx.size == 0:
        return bad
    order = idx[np.argsort(labels[idx], kind="stable")]
    b = np.searchsorted(labels[order], np.arange(n_seeds + 1))
    thr = np.full(n_seeds, np.inf)
    for cid in range(n_seeds):
        part = order[b[cid]:b[cid + 1]]
        if part.size < 3:
            continue
        ls = np.log(step[part] + 1e-300)
        med = np.median(ls)
        scale = max(1.4826 * np.median(np.abs(ls - med)), _MAD_FLOOR)
        thr[cid] = np.exp(med + _Z * scale)
    bad[idx] = step[idx] > thr[labels[idx]]
    return bad


class FPClust(ClusterMixin, BaseEstimator):
    """Front Propagation clustering. See the module docstring for the parameters."""

    def __init__(self, n_clusters=None, n_neighbors=None, detect_noise=False,
                 noise_eps=None, propagation="greedy",
                 seed_strategy="minimax_dense"):
        self.n_clusters = n_clusters
        self.n_neighbors = n_neighbors
        self.detect_noise = detect_noise
        self.noise_eps = noise_eps
        self.propagation = propagation
        self.seed_strategy = seed_strategy

    @staticmethod
    def _graph(d, idx, k):
        n = d.shape[0]
        rho = 1.0 / (d[:, :k].mean(axis=1) + 1e-9)
        rows = np.repeat(np.arange(n), k)
        W = csr_matrix((np.maximum(d[:, :k].ravel(), _EPS), (rows, idx[:, :k].ravel())),
                       shape=(n, n))
        W = W.maximum(W.T).tocsr()
        T = minimum_spanning_tree(W).tocoo()
        Tc = T.tocsr()
        Ts = (Tc + Tc.T).tocsr()
        S = W.copy()
        S.data[:] = 1.0
        big = 2.0 * float(Ts.data.max()) if Ts.nnz else 1.0
        return dict(k=k, rho=rho, T=T, Ts=Ts, S=S, big=big, comp=_components(S, n))

    @staticmethod
    def _seeds(G, K):
        """Densest point, then argmax rho x minimax distance to the nearest seed."""
        rho, Ts, big, comp = G["rho"], G["Ts"], G["big"], G["comp"]
        ok = rho >= np.quantile(rho, _RHO_Q)
        large = comp["sizes"][comp["labels"]] >= comp["min_size"]
        if (ok & large).sum() >= K:
            ok &= large
        seeds = [int(np.argmax(np.where(ok, rho, -np.inf)))]
        scores = [np.inf]
        dmin = _bottleneck(Ts, seeds[0], big)
        while len(seeds) < K:
            score = np.where(ok, rho * dmin, -np.inf)
            score[seeds] = -np.inf
            if not np.isfinite(score.max()):
                score = rho * dmin
                score[seeds] = -np.inf
            s = int(np.argmax(score))
            seeds.append(s)
            scores.append(float(score[s]))
            dmin = np.minimum(dmin, _bottleneck(Ts, s, big))
        return seeds, np.asarray(scores)

    def _select_k(self, X, graphs, k_max):
        """Joint rule: capped gap x stability^3 x modularity, margin rule."""
        n = len(X)
        curves = []
        for G in graphs:
            G["seeds"], sc = self._seeds(G, min(k_max + 1, n))
            tiny = max(float(np.max(sc[1:])), 1.0) * 1e-12
            lr = np.full(k_max + 1, -np.inf)
            for t in range(2, min(k_max, len(sc) - 1) + 1):
                lr[t] = np.log((sc[t - 1] + tiny) / (sc[t] + tiny))
            curves.append(lr)
        pooled = np.mean(curves, axis=0)
        valid = np.where(np.isfinite(pooled))[0]
        if len(valid) == 0:
            return 2, {}
        cand = valid[np.argsort(-pooled[valid])[:_N_CAND]]
        ref = graphs[len(graphs) // 2]
        info = {}
        for K in cand:
            labs = [_fill_nearest(X, _voronoi(G["T"], G["seeds"][:K], n)) for G in graphs]
            R = len(labs)
            stab = 1.0 if R == 1 else float(np.mean(
                [adjusted_rand_score(labs[i], labs[j])
                 for i in range(R) for j in range(i + 1, R)]))
            mod = float(np.mean([_modularity(ref["S"], l) for l in labs]))
            g = min(max(float(pooled[K]), 0.0), _GAP_CAP)
            info[int(K)] = dict(gap=g, stability=stab, modularity=mod,
                                score=g * max(stab, 0.0) ** 3 * max(mod, 1e-6))
        best = max(v["score"] for v in info.values())
        return max(K for K, v in info.items() if v["score"] >= _K_MARGIN * best), info

    def _check(self):
        """Validate the parameters. Returns (propagation, noise_mode) where propagation is
        'minimax' | 'greedy' | 'dijkstra' and noise_mode is None | 'poisson' | 'front'."""
        prop = {"afp": "greedy", "atfp": "dijkstra"}.get(self.propagation, self.propagation)
        if prop not in _PROPAGATIONS:
            raise ValueError(f"propagation must be one of {_PROPAGATIONS} "
                             f"(or 'afp' / 'atfp'), got {self.propagation!r}")
        if self.seed_strategy not in _SEED_STRATEGIES:
            raise ValueError(f"seed_strategy must be one of {_SEED_STRATEGIES}, "
                             f"got {self.seed_strategy!r}")

        nc = self.n_clusters
        if nc is None:
            pass
        elif isinstance(nc, str):
            if nc not in ("auto", "tree"):
                raise ValueError("n_clusters must be an int >= 1, None, 'auto' or 'tree', "
                                 f"got {nc!r}")
        elif not _is_int(nc) or nc < 1:
            raise ValueError("n_clusters must be an int >= 1, None, 'auto' or 'tree', "
                             f"got {nc!r}")

        if self.n_neighbors is not None and (not _is_int(self.n_neighbors)
                                             or self.n_neighbors < 2):
            raise ValueError(f"n_neighbors must be an int >= 2 or None, got {self.n_neighbors!r}")
        if self.noise_eps is not None and not 0.0 < self.noise_eps < 0.5:
            raise ValueError("noise_eps must be in (0, 0.5) or None")

        dn = self.detect_noise
        if isinstance(dn, (bool, np.bool_)):          # normalise once: True == "poisson"
            noise = "poisson" if dn else None
        elif isinstance(dn, str) and dn in ("poisson", "front"):
            noise = dn
        else:
            raise ValueError("detect_noise must be False, True, 'poisson' or 'front', "
                             f"got {dn!r}")
        return prop, noise

    def fit(self, X, y=None):
        prop, noise = self._check()
        X = check_array(X, dtype=np.float64, ensure_min_samples=2)
        n = len(X)
        self.n_features_in_ = X.shape[1]

        nc = self.n_clusters
        mode = "fixed" if _is_int(nc) else "tree" if nc == "tree" else "joint"
        estimated = mode != "fixed"
        k0 = self.n_neighbors if self.n_neighbors is not None else (
            _K_AUTO if estimated else _K_FIXED)
        k = int(max(2, min(k0, n - 1)))
        kn = int(min(_K_NOISE, n - 1))                    # noise k, independent of the graph k

        ks = (sorted({int(max(2, min(kk, n - 1))) for kk in _K_STAB + (k,)})
              if mode == "joint" else [k])
        d, idx = _knn(X, max(ks[-1], kn))
        graphs = [self._graph(d, idx, kk) for kk in ks]
        G = graphs[ks.index(k)]
        speeds = np.maximum(G["rho"], 1e-9)

        # ---- number of clusters
        self.k_info_ = None
        if mode == "joint":
            k_max = int(max(2, min(_MAX_K, n - 1, n // 10)))
            K, self.k_info_ = self._select_k(X, graphs, k_max)
        elif mode == "tree":
            K = _estimate_k_tree(d[:, :k], idx[:, :k])
        else:
            K = int(min(nc, n))

        # ---- seeds
        if self.seed_strategy == "farthest":
            seeds = _seeds_farthest(X, speeds, G["comp"], K)
        elif mode == "joint":
            seeds = G["seeds"][:K]
        else:
            seeds = self._seeds(G, K)[0]

        # ---- propagation (+ front-specific noise when detect_noise == "front")
        front = noise == "front"
        rejected = np.zeros(n, bool)
        if prop == "minimax":
            labels = _voronoi(G["T"], seeds, n)
            if front:
                bad = _step_noise(labels, d[:, :k].mean(axis=1) ** 2, len(seeds))
                if bad.sum() <= _MAX_NOISE_FRAC * n:
                    rejected = bad
        elif prop == "greedy":
            if front:
                labels, rej = _afp(G["S"], speeds, seeds, _TAU)
                if (labels < 0).sum() > _MAX_NOISE_FRAC * n:        # valve
                    labels, _ = _afp(G["S"], speeds, seeds)
                else:
                    rejected = rej
            else:
                labels, _ = _afp(G["S"], speeds, seeds)
        else:
            labels, step = _atfp(X, G["S"], speeds, seeds)
            if front:
                bad = _step_noise(labels, step, len(seeds))
                if bad.sum() <= _MAX_NOISE_FRAC * n:
                    rejected = bad
        labels = np.asarray(labels).copy()
        labels[rejected] = -1
        labels = _fill_nearest(X, labels, exclude=rejected)

        if estimated:                                    # dissolve tiny clusters
            ids, cnt = np.unique(labels[labels >= 0], return_counts=True)
            small = ids[cnt < max(2, int(_MIN_CLUSTER_FRAC * n))]
            if 0 < len(small) < len(ids):
                labels[np.isin(labels, small)] = -1
                labels = _fill_nearest(X, labels, exclude=rejected)

        # ---- Poisson noise (k = 20, whatever n_neighbors is);
        #      small clusters are noise too when K is estimated
        self.noise_mask_ = rejected.copy()
        if noise == "poisson":
            m = _intrinsic_dim(d[:, :kn], X.shape[1])
            self.noise_mask_ = _noise_mask(d[:, :kn], labels, kn, m, self.noise_eps,
                                           min_size=kn if estimated else 0)
            labels = labels.copy()
            labels[self.noise_mask_] = -1

        out = -np.ones_like(labels)
        for new, old in enumerate(np.unique(labels[labels >= 0])):
            out[labels == old] = new
        self.labels_, self.seeds_ = out, seeds
        self.n_clusters_ = int(out.max()) + 1 if (out >= 0).any() else 0
        return self


if __name__ == "__main__":
    from sklearn.datasets import make_blobs

    rng = np.random.default_rng(0)
    Xb, _ = make_blobs(n_samples=800, centers=3, cluster_std=0.6, random_state=0)
    lo, hi = Xb.min(0) - 2, Xb.max(0) + 2
    X = np.vstack([Xb, rng.uniform(lo, hi, size=(200, 2))])
    for nc in (None, "tree", 3):
        for prop in ( "greedy","minimax", "dijkstra"):
            for noise in (False, "poisson", "front"):
                lab = FPClust(n_clusters=nc, propagation=prop,
                               detect_noise=noise).fit_predict(X)
                print(f"K={nc!s:5} {prop:9s} noise={noise!s:8} "
                      f"clusters={len(set(lab) - {-1})} noise_pts={(lab == -1).sum()}")
