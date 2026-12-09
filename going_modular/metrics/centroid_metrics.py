"""Centroid-based metrics cho bài toán nhận diện khuôn mặt open-set.

Metric chính:
- centroid_margin: margin cosine trung bình giữa mẫu và centroid ID của nó
  (leave-one-out) so với centroid ID khác gần nhất.
- d_prime: độ tách biệt phân bố genuine/impostor theo signal detection theory.
- fisher_ratio: tỉ số scatter between-class / within-class (LDA).
- eer, verification_auc: verification trên phân bố cặp same/different ID.
- tar_at_far_*: TAR tại FAR thấp, ước lượng bằng EVT (GPD tail) + bootstrap CI.
"""

import numpy as np
import torch

from .stat_utils import (
    bootstrap_ci,
    compute_auc,
    compute_eer,
    far_key,
    pair_scores,
    tar_at_far,
)

DEFAULT_FAR_TARGETS = (1e-2, 1e-3, 1e-4)


def _to_numpy(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _l2_normalize(x, eps=1e-12):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + eps)


def _compute_core(ids, embeddings, far_targets=DEFAULT_FAR_TARGETS, use_evt=True):
    """Tính toàn bộ metric trên một tập (ids, embeddings)."""
    ids = _to_numpy(ids).astype(str).ravel()
    emb = _to_numpy(embeddings).astype(np.float64)
    if emb.ndim != 2:
        raise ValueError(f"embeddings phải có shape [N, D], nhận được {emb.shape}")

    n, dim = emb.shape
    emb = _l2_normalize(emb)

    unique, inv = np.unique(ids, return_inverse=True)
    n_classes = len(unique)

    sums = np.zeros((n_classes, dim), dtype=np.float64)
    np.add.at(sums, inv, emb)
    counts = np.bincount(inv, minlength=n_classes).astype(np.float64)

    class_means = sums / counts[:, None]  # mean thô (dùng cho Fisher)
    centroids = _l2_normalize(class_means)  # centroid chuẩn hóa (dùng cho cosine)

    # cosine similarity mẫu -> mọi centroid
    sim = emb @ centroids.T  # [N, C]
    own_sim = sim[np.arange(n), inv]

    # Leave-one-out centroid: bỏ chính mẫu i khỏi tổng của ID nó
    sum_excl = sums[inv] - emb
    norm_excl = np.linalg.norm(sum_excl, axis=1)
    valid_loo = norm_excl > 1e-12
    s_plus = np.empty(n, dtype=np.float64)
    s_plus[valid_loo] = np.sum(emb[valid_loo] * sum_excl[valid_loo], axis=1) / norm_excl[valid_loo]
    # ID chỉ có 1 mẫu: không thể LOO, fallback về cosine với centroid (gồm chính nó)
    s_plus[~valid_loo] = own_sim[~valid_loo]

    if n_classes >= 2:
        sim_masked = sim.copy()
        sim_masked[np.arange(n), inv] = -np.inf
        s_minus = sim_masked.max(axis=1)
        margins = s_plus - s_minus
    else:
        margins = np.zeros(n, dtype=np.float64)

    # Fisher ratio (trên embedding đã L2-normalize)
    mean_all = emb.mean(axis=0)
    between = float(np.sum(counts * np.sum((class_means - mean_all) ** 2, axis=1)))
    within = float(np.sum((emb - class_means[inv]) ** 2))
    fisher_ratio = between / (within + 1e-12)

    # Verification trên các cặp same/different identity
    genuine, impostor = pair_scores(ids, emb)
    has_both = len(genuine) > 0 and len(impostor) > 0

    if has_both:
        mu_g, mu_i = genuine.mean(), impostor.mean()
        d_prime = float(
            (mu_g - mu_i)
            / np.sqrt(0.5 * (genuine.var() + impostor.var()) + 1e-12)
        )
        eer, eer_threshold = compute_eer(genuine, impostor)
        verification_auc = compute_auc(genuine, impostor)
    else:
        d_prime = float("nan")
        eer, eer_threshold, verification_auc = float("nan"), float("nan"), float("nan")

    tars = {}
    tars_thresholds = {}
    tars_evt = {}
    for far in far_targets:
        if has_both:
            tar, thr, used_evt = tar_at_far(genuine, impostor, far, use_evt=use_evt)
        else:
            tar, thr, used_evt = float("nan"), float("nan"), False
        key = far_key(far)
        tars[key] = float(tar)
        tars_thresholds[key] = float(thr)
        tars_evt[key] = bool(used_evt)

    return {
        "centroid_margin": float(np.mean(margins)),
        "centroid_margin_p5": float(np.percentile(margins, 5)),
        "centroid_margin_min": float(np.min(margins)),
        "d_prime": float(d_prime),
        "fisher_ratio": float(fisher_ratio),
        "eer": float(eer),
        "eer_threshold": float(eer_threshold),
        "verification_auc": float(verification_auc),
        **tars,
        "n_ids": int(n_classes),
        "n_samples": int(n),
        "n_singleton_ids": int(np.sum(counts <= 1)),
    }


def compute_centroid_metrics(
    dataloader_or_data,
    model=None,
    device=None,
    n_boot=0,
    far_targets=DEFAULT_FAR_TARGETS,
    seed=42,
    use_evt=True,
):
    """Tính metric centroid.

    Args:
        dataloader_or_data: DataLoader hoặc dict đã gather từ `gather_data`.
        model, device: cần khi truyền DataLoader.
        n_boot: số lần bootstrap; 0 = tắt (dùng trong training cho nhanh).
        far_targets: các mức FAR cần TAR.
        seed: seed bootstrap.
        use_evt: dùng EVT cho TAR@FAR (mặc định bật).
    """
    if isinstance(dataloader_or_data, dict):
        data = dataloader_or_data
    else:
        from .roc_auc import gather_data

        data = gather_data(dataloader_or_data, model, device)

    ids = _to_numpy(data["all_ids"])
    emb = _to_numpy(data["all_embeddings"])

    result = _compute_core(ids, emb, far_targets=far_targets, use_evt=use_evt)

    if n_boot and n_boot > 0:
        # Bootstrap dùng empirical TAR (không fit EVT) để tránh scipy fit hàng nghìn lần.
        ci = bootstrap_ci(
            ids,
            lambda idx: _compute_core(
                ids[idx], emb[idx], far_targets=far_targets, use_evt=False
            ),
            n_boot=n_boot,
            seed=seed,
        )
        for key, bounds in ci.items():
            if key in ("n_ids", "n_samples", "n_singleton_ids"):
                continue
            result[f"{key}_ci"] = bounds

    return result
