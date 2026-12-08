"""
Evaluation: does distance in embedding space track distance in the tree of life?

Two families of tests (matching the presentation):

A. DISTANCE CORRELATION (Spearman + Mantel)
   - Embedding distance  = cosine distance between two clips' vectors.
   - Taxonomic distance  = how many of the 6 ranks (phylum..species) you have to climb
     before the two animals share an ancestor group. Dog vs cat = 3 (share order
     Carnivora, differ at family). Dog vs frog = 5 (share only phylum Chordata).
     Rooster vs hen = 0 (same species!). A rank marked MIXED never counts as shared.
   - Spearman rho between the two sets of pairwise distances says whether they rise
     together. But pairs aren't independent (every clip appears in many pairs), so
     the usual p-value is wrong. The Mantel test fixes that: shuffle which animal is
     which, recompute rho thousands of times, and see how often chance does as well.
   - Partial Mantel: same, after removing what's explained by a competing hypothesis
     (AudioSet's own grouping: pets / livestock / wild). PANNs and VGGish were trained
     on AudioSet labels, so they might mirror that grouping rather than biology.

   We run it at two levels:
   - clip level  (all clip pairs). Dominated by "same class sounds alike", which is
     expected; it's a sanity check more than a finding.
   - class level (one centroid per category, only BETWEEN-category pairs). This is
     the real question: is cow closer to sheep than to crow?

B. HIERARCHICAL RETRIEVAL (precision@k at each rank)
   For each clip, find its k nearest neighbours and ask what fraction share its
   class / order / family / ... Compare to chance (what you'd get with random
   neighbours). Run it twice: allowing same-category neighbours, and excluding them
   (the interesting version: when a cow's neighbour ISN'T a cow, is it a sheep?).
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .data import MIXED, RANKS


# ---------- distance matrices ----------
def cosine_distance_matrix(X):
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return np.clip(1.0 - Xn @ Xn.T, 0.0, 2.0)


def taxonomic_distance_matrix(tax_rows: pd.DataFrame):
    """tax_rows: DataFrame with RANKS columns, one row per item. Returns ints 0..6."""
    T = tax_rows[RANKS].to_numpy()
    n = len(T)
    shared_depth = np.zeros((n, n), dtype=int)
    still_shared = np.ones((n, n), dtype=bool)
    for r in range(len(RANKS)):
        col = T[:, r]
        eq = (col[:, None] == col[None, :]) & (col[:, None] != MIXED)
        still_shared &= eq
        shared_depth += still_shared
    return len(RANKS) - shared_depth


def group_distance_matrix(labels):
    labels = np.asarray(labels)
    return (labels[:, None] != labels[None, :]).astype(float)


# ---------- Mantel ----------
def _upper(M):
    i, j = np.triu_indices(M.shape[0], k=1)
    return M[i, j]


def _rank_matrix(M):
    """Replace upper-triangle entries by their ranks (Spearman = Pearson on ranks)."""
    n = M.shape[0]
    R = np.zeros_like(M, dtype=float)
    i, j = np.triu_indices(n, k=1)
    R[i, j] = rankdata(M[i, j])
    return R + R.T


def _pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def _residualize(y, z):
    Z = np.column_stack([np.ones_like(z), z])
    beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
    return y - Z @ beta


def mantel(D_emb, D_tax, D_control=None, permutations=9999, seed=0):
    """Spearman Mantel test (one-sided: larger tax distance -> larger emb distance).

    If D_control is given, runs a partial Mantel test controlling for it.
    Returns dict(rho, p, permutations).
    """
    rng = np.random.default_rng(seed)
    RE, RT = _rank_matrix(D_emb), _rank_matrix(D_tax)
    t = _upper(RT)
    if D_control is not None:
        c = _upper(_rank_matrix(D_control))
        t = _residualize(t, c)
    def stat(RE_):
        e = _upper(RE_)
        if D_control is not None:
            e = _residualize(e, c)
        return _pearson(e, t)
    obs = stat(RE)
    n = RE.shape[0]
    ge = 1
    for _ in range(permutations):
        p = rng.permutation(n)
        ge += stat(RE[np.ix_(p, p)]) >= obs
    return {"rho": obs, "p": ge / (permutations + 1), "permutations": permutations}


# ---------- retrieval ----------
def retrieval_by_rank(D_emb, meta: pd.DataFrame, ks=(1, 5, 10), exclude_same_category=False):
    """precision@k (fraction of top-k neighbours sharing the rank) and hit@k
    (at least one of top-k shares it), with a random-neighbour chance baseline.

    Queries whose own value at a rank is MIXED are skipped for that rank.
    """
    n = len(meta)
    cats = meta["category"].to_numpy()
    D = D_emb.copy().astype(float)
    np.fill_diagonal(D, np.inf)
    # never count another cut of the SAME original recording as a neighbour
    rec = meta["recording"].to_numpy()
    D[rec[:, None] == rec[None, :]] = np.inf
    if exclude_same_category:
        D[cats[:, None] == cats[None, :]] = np.inf
    valid = np.isfinite(D)
    order = np.argsort(D, axis=1)

    rows = []
    for rank in RANKS:
        v = meta[rank].to_numpy()
        match = (v[:, None] == v[None, :]) & (v[:, None] != MIXED)
        q = v != MIXED
        if not q.any():
            continue
        chance = (match & valid).sum(1)[q] / valid.sum(1)[q]
        for k in ks:
            nn = order[:, :k]
            m = np.take_along_axis(match, nn, axis=1)[q]
            rows.append({
                "rank": rank, "k": k, "n_queries": int(q.sum()),
                "precision_at_k": m.mean(), "hit_at_k": m.any(1).mean(),
                "chance_precision": chance.mean(),
                "chance_hit": (1 - (1 - chance) ** k).mean(),  # approx (with replacement)
            })
    return pd.DataFrame(rows)


def class_centroids(X, meta):
    cats = list(dict.fromkeys(meta["category"]))
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    C = np.stack([Xn[meta["category"].to_numpy() == c].mean(0) for c in cats])
    return C, cats
