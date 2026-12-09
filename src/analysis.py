"""
Computation layer

Sections
1. Statistics
2. Algorithms
3. Cached computations for the Clusters & projections
"""

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.cluster import hierarchy  # hierarquical trees and distance matrices
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import calinski_harabasz_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors

from src.data import load_data


# 1. Statistics
# Statistics used by the dashboard and the exploratory notebook.


HORIZON = 60          # months shown: the first 5 years
MIN_KNOWN = 10        # a curve stops when fewer patients have a known status


def survival_share(time, event, horizon: int = HORIZON) -> pd.DataFrame: #  share = alive / (alive + dead), dead when t_dead < horizon
    """Share of patients alive at each month 0..horizon, among patients whose status is known.
    """
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=float)
    keep = ~(np.isnan(t) | np.isnan(e)) # patients with missing time or event are dropped
    t, e = t[keep], e[keep]
    months = np.arange(0, horizon + 1)
    alive = (t[None, :] > months[:, None]).sum(axis=1)
    dead = ((e[None, :] == 1) & (t[None, :] <= months[:, None])).sum(axis=1)
    known = alive + dead
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(known > 0, alive / known, np.nan)
    out = pd.DataFrame({"month": months, "alive": alive, "dead": dead, "known": known, "survival": share})
    return out[out["known"] >= MIN_KNOWN]


def survival_at(curve: pd.DataFrame, month: int) -> float: # curve is the survival_share fn above
    """Value of a survival_share curve at a given month (NaN if not available)"""
    row = curve.loc[curve["month"] == month, "survival"]
    return float(row.iloc[0]) if len(row) else float("nan")


def mutual_information(x, y) -> float:
    """Normalized mutual information between two categorical variables"""
    return float(normalized_mutual_info_score(np.asarray(x).astype(str),
                                              np.asarray(y).astype(str)))


def mutual_information_matrix(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Symmetric matrix of normalized mutual information for categorical columns."""
    m = pd.DataFrame(np.eye(len(columns)), index=columns, columns=columns)
    for i, a in enumerate(columns):
        for b in columns[i + 1:]:
            m.loc[a, b] = m.loc[b, a] = mutual_information(df[a], df[b])
    return m


# 2. Dimensionality reduction, clustering and quality measures

SEED = 2026

# Dimensionality reduction
def pca(X, n_components: int | None = None) -> tuple[np.ndarray, PCA]:
    """Linear DR. Returns (scores, fitted model)"""
    model = PCA(n_components=n_components, random_state=SEED)
    scores = model.fit_transform(np.asarray(X))
    return scores, model


def tsne(X, perplexity: float = 30.0, seed: int = SEED) -> np.ndarray:
    """Non-linear DR preserving local neighbourhoods (2-D)"""
    return TSNE(
        n_components=2, perplexity=perplexity, init="pca", random_state=seed
    ).fit_transform(np.asarray(X))


def umap(X, n_neighbors: int = 15, min_dist: float = 0.1, seed: int = SEED) -> np.ndarray:
    """Non-linear DR balancing local and global structure (2-D)"""
    import umap as umap_lib  # imported late: numba compilation takes a few seconds

    return umap_lib.UMAP(n_components=2, n_neighbors=n_neighbors, min_dist=min_dist,
                         random_state=seed, n_jobs=1  # a fixed seed forces 1 thread anyway
                         ).fit_transform(np.asarray(X))


# Clustering
def kmeans(X, k: int, seed: int = SEED) -> np.ndarray:
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(np.asarray(X))


LINKAGES = ("ward", "centroid", "average", "complete", "single") 
# ward was introduced as we were not satisfied by the results of others


def linkage_tree(X, linkage: str = "ward") -> np.ndarray:
    """Full agglomerative merge tree (SciPy linkage matrix Z) for the dendrogram"""
    if linkage not in LINKAGES:
        raise ValueError(f"linkage must be one of {LINKAGES}")
    return hierarchy.linkage(np.asarray(X, dtype=float), method=linkage, metric="euclidean")
    # SciPy is used instead of scikit-learn because it offers centroid linkage and returns the whole tree


def cut_tree(Z: np.ndarray, k: int) -> np.ndarray:
    """Cut a merge tree into (at most) k clusters; labels start at 0"""
    return hierarchy.fcluster(Z, t=k, criterion="maxclust") - 1


def hierarchical(X, k: int, linkage: str = "ward") -> np.ndarray:
    """Agglomerative clustering; linkage in LINKAGES (Ward = default, see report)"""
    return cut_tree(linkage_tree(X, linkage), k)


def count_inversions(Z: np.ndarray) -> int:
    """Merges drawn lower than the previous one"""
    return int((np.diff(Z[:, 2]) < 0).sum()) # a tree with inversions cannot be cut cleanly.


def dbscan(X, eps: float, min_samples: int = 5) -> np.ndarray:
    """Density-based clustering; label -1 = noise."""
    return DBSCAN(eps=eps, min_samples=min_samples).fit_predict(np.asarray(X))


def k_distance(X, k: int = 5) -> np.ndarray:
    """Distance of every point to its k-th nearest neighbour, sorted ascending"""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(np.asarray(X))
    dist, _ = nn.kneighbors()
    return np.sort(dist[:, k - 1]) # We search for the "knee" of the curse
    # k - 1 because min_samples counts the point itself


def purity(labels, reference) -> float:
    """Share of patients whose cluster's majority reference label is their own"""
    # 'table' carries one row per cluster, one column per subtype
    table = pd.crosstab(np.asarray(labels), np.asarray(reference).astype(str)) 
    return float(table.max(axis=1).sum() / table.to_numpy().sum())
    # Purity always growns with k, so purity is comaprable at equals


def choose_k_table(X, k_values=range(2, 11), seed: int = SEED) -> pd.DataFrame:
    """K-means quality for several k: W, B and the Calinski-Harabasz index"""
    X = np.asarray(X)
    total_ss = float(((X - X.mean(axis=0)) ** 2).sum())
    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        w = float(model.inertia_)
        rows.append(
            {
                "k": k, # 
                "within_ss": w, # how tightt the clusters are
                "between_ss": total_ss - w,  # how far apart the clusters are
                "calinski_harabasz": calinski_harabasz_score(X, model.labels_),
            }
        )
    return pd.DataFrame(rows)


# DR quality: co-ranking matrix, Q_NX(K), R_NX(K)
def _neighbour_ranks(X) -> np.ndarray:
    """R[i, j] = rank of j among i's neighbours (0 = nearest). self gets N-1"""
    D = squareform(pdist(np.asarray(X, dtype=float))) # compute all distances
    np.fill_diagonal(D, np.inf)
    order = np.argsort(D, axis=1, kind="stable")
    n = len(D)
    ranks = np.empty_like(order)
    ranks[np.arange(n)[:, None], order] = np.arange(n)[None, :]
    return ranks


def rnx_curve(X_high, X_low) -> pd.DataFrame:
    """Neighbourhood preservation for every neighbourhood size K = 1 .. N-2"""
    n = len(X_high)
    r_high = _neighbour_ranks(X_high)
    r_low = _neighbour_ranks(X_low)
    off_diag = ~np.eye(n, dtype=bool)
    flat = r_high[off_diag] * (n - 1) + r_low[off_diag]
    coranking = np.bincount(flat, minlength=(n - 1) ** 2).reshape(n - 1, n - 1)
    cumulative = coranking.cumsum(axis=0).cumsum(axis=1)

    K = np.arange(1, n - 1)
    q_nx = cumulative[K - 1, K - 1] / (K * n)
    r_nx = ((n - 1) * q_nx - K) / (n - 1 - K)
    return pd.DataFrame({"K": K, "Q_NX": q_nx, "R_NX": r_nx})


def rnx_auc(curve: pd.DataFrame) -> float:  # Higher is better
    """Area under R_NX with a log-scale weighting of K"""
    K = curve["K"].to_numpy()
    return float(np.sum(curve["R_NX"].to_numpy() / K) / np.sum(1.0 / K))


# 3. Cached computations for the Clusters & projections page
MIN_PATIENTS = 20


def ids_key(ids) -> tuple:
    return tuple(sorted(int(i) for i in ids))


@lru_cache(maxsize=8)
def genes(ids: tuple) -> np.ndarray:
    return load_data().mrna.loc[list(ids)].to_numpy()


@lru_cache(maxsize=16)
def projection(method: str, p1: float, p2: float, ids: tuple) -> tuple[np.ndarray, tuple]:
    """2-D coordinates + extra info (explained variance of PC1, PC2 for PCA)"""
    X = genes(ids)
    n = len(ids)
    if method == "pca":
        scores, model = pca(X, 2)
        return scores, tuple(model.explained_variance_ratio_[:2])
    if method == "tsne":
        perplexity = min(p1, max(2.0, (n - 1) / 3))         # t-SNE needs perplexity < n
        return tsne(X, perplexity=perplexity), (perplexity,)
    n_neighbors = int(min(p1, n - 1))
    return umap(X, n_neighbors=n_neighbors, min_dist=p2), (n_neighbors, p2)


def space(name: str, proj: tuple, ids: tuple) -> np.ndarray:
    return genes(ids) if name == "genes" else projection(*proj, ids)[0]


@lru_cache(maxsize=8)
def cached_linkage_tree(linkage: str, space_name: str, proj: tuple, ids: tuple) -> np.ndarray:
    return linkage_tree(space(space_name, proj, ids), linkage)


@lru_cache(maxsize=16)
def cached_k_distance(min_samples: int, space_name: str, proj: tuple, ids: tuple) -> np.ndarray:
    # scikit-learn's min_samples counts the point itself -> k = min_samples - 1
    return k_distance(space(space_name, proj, ids), max(1, min_samples - 1))


@lru_cache(maxsize=16)
def cluster_labels(algo: str, k: int, linkage: str, eps_pct: float, min_samples: int,
                   space_name: str, proj: tuple, ids: tuple) -> tuple[np.ndarray, dict]:
    """Raw labels (DBSCAN noise = -1) + info shown to the user."""
    X = space(space_name, proj, ids)
    if algo == "kmeans":
        return kmeans(X, k), {}
    if algo == "hierarchical":
        Z = cached_linkage_tree(linkage, space_name, proj, ids)
        return cut_tree(Z, k), {"inversions": count_inversions(Z)}
    kd = cached_k_distance(min_samples, space_name, proj, ids)
    eps = float(np.percentile(kd, eps_pct))
    return dbscan(X, eps=eps, min_samples=min_samples), {"eps": eps}


@lru_cache(maxsize=8)
def choose_k(space_name: str, proj: tuple, ids: tuple, k_max: int = 8) -> pd.DataFrame:
    """W, B and Calinski-Harabasz for K-means with k = 2..k_max (3 random starts each, for speed)."""
    X = space(space_name, proj, ids)
    total = float(((X - X.mean(axis=0)) ** 2).sum())
    rows = []
    for k in range(2, k_max + 1):
        model = KMeans(n_clusters=k, n_init=3, random_state=SEED).fit(X)
        rows.append({"k": k, "W": float(model.inertia_), "B": total - float(model.inertia_),
                     "CH": calinski_harabasz_score(X, model.labels_)})
    return pd.DataFrame(rows)


@lru_cache(maxsize=8)
def pca_variance(ids: tuple) -> np.ndarray:
    """Share of the total variance explained by each principal component (all of them), for the scree plot."""
    return pca(genes(ids))[1].explained_variance_ratio_


@lru_cache(maxsize=8)
def rnx(proj: tuple, ids: tuple) -> tuple[np.ndarray, np.ndarray, float]:
    """R_NX(K) of the projection w.r.t. the 489-D space, sampled on a log grid of K."""
    curve = rnx_curve(genes(ids), projection(*proj, ids)[0])
    auc = rnx_auc(curve)
    pick = np.unique(np.geomspace(1, len(curve), 150).astype(int)) - 1
    return curve["K"].to_numpy()[pick], curve["R_NX"].to_numpy()[pick], auc


def branch_members(node: int, linkage: str, space_name: str, proj: tuple, ids: tuple) -> list[int]:
    """Patient ids under a node of the merge tree (for clicking a dendrogram branch)"""
    Z = cached_linkage_tree(linkage, space_name, proj, ids)
    nodes = hierarchy.to_tree(Z, rd=True)[1]
    return [ids[i] for i in nodes[node].pre_order()]


def name_clusters(raw: np.ndarray) -> np.ndarray:
    """'C1' = largest cluster, 'C2' = next...; DBSCAN noise -> 'Noise'"""
    raw = np.asarray(raw)
    sizes = pd.Series(raw[raw >= 0]).value_counts()
    names = {lab: f"C{i + 1}" for i, lab in enumerate(sizes.index)}
    return np.array([names.get(r, "Noise") for r in raw], dtype=object)
