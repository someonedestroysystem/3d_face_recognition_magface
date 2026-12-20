"""Các tiện ích thống kê dùng chung cho metric.

Bao gồm:
- EER / AUROC / TAR@FAR (empirical)
- EVT (Extreme Value Theory) hiệu chỉnh đuôi phân bố impostor bằng GPD
- Bootstrap CI theo cụm (cluster bootstrap trên identity)
- Pair scores same/different identity
"""

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import genpareto


def to_numpy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def l2_normalize(x, eps=1e-12):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + eps)


def as_1d_float(x):
    return np.asarray(x, dtype=np.float64).ravel()


def far_key(far):
    """Key ổn định cho TAR@FAR, ví dụ 1e-2 -> 'tar_at_far_1e-2'."""
    return f"tar_at_far_{far:.0e}".replace("e-0", "e-")


def pair_scores(ids, embeddings):
    """Trả về (genuine_scores, impostor_scores) từ cosine similarity.

    Args:
        ids: array [N]
        embeddings: array [N, D]
    """
    ids = np.asarray(ids)
    emb = np.asarray(embeddings, dtype=np.float64)
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)

    n = len(ids)
    if n < 2:
        return np.array([]), np.array([])

    sim = emb @ emb.T
    iu = np.triu_indices(n, k=1)
    scores = sim[iu]
    same = ids[iu[0]] == ids[iu[1]]
    return scores[same], scores[~same]


def compute_eer(genuine, impostor):
    """EER và threshold tại EER."""
    g = as_1d_float(genuine)
    i = as_1d_float(impostor)
    if len(g) == 0 or len(i) == 0:
        return float("nan"), float("nan")

    scores = np.concatenate([g, i])
    labels = np.concatenate([np.ones(len(g)), np.zeros(len(i))])
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0), float(thresholds[idx])


def compute_auc(genuine, impostor):
    g = as_1d_float(genuine)
    i = as_1d_float(impostor)
    if len(g) == 0 or len(i) == 0:
        return float("nan")
    scores = np.concatenate([g, i])
    labels = np.concatenate([np.ones(len(g)), np.zeros(len(i))])
    return float(roc_auc_score(labels, scores))


def fit_gpd_tail(impostor_scores, tail_quantile=0.9, min_tail=20):
    """Fit Generalized Pareto Distribution cho đuôi trên của impostor scores.

    Returns:
        dict(u, xi, sigma, n, n_tail) hoặc None nếu không đủ dữ liệu.
    """
    s = np.sort(as_1d_float(impostor_scores))
    n = len(s)
    if n < 2 * min_tail:
        return None

    u = float(np.quantile(s, tail_quantile))
    excess = s[s > u] - u
    if len(excess) < min_tail:
        return None

    try:
        xi, loc, sigma = genpareto.fit(excess, floc=0)
    except Exception:
        return None

    if not np.isfinite(xi) or not np.isfinite(sigma) or sigma <= 0:
        return None

    return {
        "u": u,
        "xi": float(xi),
        "sigma": float(sigma),
        "n": int(n),
        "n_tail": int(len(excess)),
        "tail_quantile": float(tail_quantile),
    }


def evt_far_at_threshold(threshold, evt):
    """Ước lượng FAR tại threshold bằng EVT (GPD)."""
    if evt is None:
        return float("nan")
    u, xi, sigma = evt["u"], evt["xi"], evt["sigma"]
    if threshold <= u:
        return float("nan")
    excess = threshold - u
    try:
        surv = genpareto.sf(excess, c=xi, loc=0, scale=sigma)
    except Exception:
        return float("nan")
    return float((evt["n_tail"] / evt["n"]) * surv)


def evt_threshold_at_far(far, evt):
    """Threshold tại FAR mục tiêu dùng EVT; fallback None nếu ngoài vùng fit."""
    if evt is None or far <= 0:
        return None
    tail_mass = evt["n_tail"] / evt["n"]
    if far >= tail_mass:
        return None

    p = far / tail_mass  # xác suất vượt ngưỡng trong phần đuôi
    if not (0 < p < 1):
        return None

    try:
        x = genpareto.isf(p, c=evt["xi"], loc=0, scale=evt["sigma"])
    except Exception:
        return None

    if not np.isfinite(x):
        return None
    return float(evt["u"] + x)


def tar_at_far(genuine, impostor, far, use_evt=True, tail_quantile=0.9, evt=None):
    """TAR tại FAR mục tiêu. Trả về (tar, threshold, used_evt)."""
    g = as_1d_float(genuine)
    i = as_1d_float(impostor)
    if len(g) == 0 or len(i) == 0:
        return float("nan"), float("nan"), False

    threshold = None
    used_evt = False

    if use_evt:
        if evt is None:
            evt = fit_gpd_tail(i, tail_quantile=tail_quantile)
        threshold = evt_threshold_at_far(far, evt)
        used_evt = threshold is not None

    if threshold is None:
        # empirical: threshold sao cho xấp xỉ `far` phần impostor vượt ngưỡng
        threshold = float(np.quantile(i, 1.0 - far))

    tar = float(np.mean(g >= threshold))
    return tar, float(threshold), used_evt


def bootstrap_ci(group_ids, stat_fn, n_boot=1000, ci=0.95, seed=42, distributed=None):
    """Cluster bootstrap: resample identity (group) có hoàn lại.

    stat_fn(indices) -> dict[str, float] chỉ chứa các scalar cần lấy CI.
    Khi chạy DDP, các lần resample được chia đều cho các rank nhưng chuỗi RNG
    và kết quả CI không phụ thuộc số rank.
    """
    from ..utils.gpu import all_gather_objects, get_rank, get_world_size, is_distributed

    group_ids = np.asarray(group_ids)
    unique = np.unique(group_ids)
    if n_boot <= 0 or len(unique) < 2:
        return {}

    use_dist = is_distributed() if distributed is None else bool(distributed and is_distributed())
    rank = get_rank() if use_dist else 0
    world_size = get_world_size() if use_dist else 1

    rng = np.random.default_rng(seed)
    results = []

    for i in range(n_boot):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([np.flatnonzero(group_ids == g) for g in sampled])
        if use_dist and (i % world_size != rank):
            continue
        try:
            out = stat_fn(idx)
        except Exception:
            continue
        if out is not None:
            results.append(out)

    if use_dist:
        gathered = all_gather_objects(results)
        results = [out for chunk in gathered for out in chunk]

    if not results:
        return {}

    low_p = (1.0 - ci) / 2.0 * 100.0
    high_p = (1.0 + ci) / 2.0 * 100.0

    cis = {}
    for key in results[0].keys():
        vals = np.array([r[key] for r in results], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            cis[key] = (float("nan"), float("nan"))
        else:
            cis[key] = (
                float(np.percentile(vals, low_p)),
                float(np.percentile(vals, high_p)),
            )
    return cis
