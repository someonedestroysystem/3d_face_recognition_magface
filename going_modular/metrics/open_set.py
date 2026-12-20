"""Đánh giá open-set trên probe/gallery.

Các metric:
- Identification: Rank-1, Rank-5, Rank-10, CMC, mAP.
- Verification: EER, AUROC, TAR@FAR (empirical + EVT).
- Open-set identification: DIR@FAR (Detection and Identification Rate).

Gallery được gộp theo identity: mỗi ID là trung bình các embedding L2-normalized
(1 template / ID). Probe giữ nguyên từng ảnh.
"""

import numpy as np
import torch

from ..utils.gpu import (
    all_gather_objects,
    all_gather_padded_tensor,
    get_rank,
    is_distributed,
)
from .stat_utils import (
    bootstrap_ci,
    compute_auc,
    compute_eer,
    far_key,
    fit_gpd_tail,
    l2_normalize as _l2_normalize,
    tar_at_far,
    to_numpy as _to_numpy,
)

DEFAULT_FAR_TARGETS = (1e-2, 1e-3, 1e-4)


def split_open_set_data(data):
    """Tách dữ liệu embedding của test_set theo cột `subset` thành probe/gallery."""
    subset = data.get("subset")
    if subset is None:
        raise ValueError(
            "Cần cột 'subset' (probe/gallery) trong test_set.csv để đánh giá open-set"
        )

    subset = np.asarray(subset).astype(str)
    ids = np.asarray(data["ids"])
    embeddings = np.asarray(data["embeddings"])
    sessions = data.get("sessions")
    sessions = None if sessions is None else np.asarray(sessions)

    output = {}
    for name in ("probe", "gallery"):
        mask = subset == name
        if not np.any(mask):
            raise ValueError(f"Không có mẫu subset={name!r} trong test_set.csv")
        output[name] = {
            "ids": ids[mask],
            "embeddings": embeddings[mask],
            "subset": subset[mask],
            "sessions": None if sessions is None else sessions[mask],
        }
    return output["probe"], output["gallery"]


@torch.no_grad()
def gather_embeddings(dataloader, model, device):
    """Thu embedding ID (đã L2-normalize) cho dataloader shuffle=False.

    Trả về dict: ids, embeddings, subset, sessions (nếu có).
    """
    if getattr(dataloader, "shuffle", False):
        raise ValueError("Open-set evaluation cần dataloader shuffle=False")

    model.eval()
    embeddings = []

    for batch in dataloader:
        images = batch[0] if isinstance(batch, (list, tuple)) else batch
        images = images.to(device, non_blocking=True)

        if hasattr(model, "get_id_embedding_l2_norm"):
            emb = model.get_id_embedding_l2_norm(images)
        else:
            out = model.get_result(images)
            emb = out[0] if isinstance(out, (list, tuple)) else out
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)

        embeddings.append(emb.detach().cpu().numpy())

    local_emb = (
        np.concatenate(embeddings, axis=0).astype(np.float64)
        if embeddings
        else np.empty((0, 0), dtype=np.float64)
    )

    df = getattr(dataloader.dataset, "df", None)
    if df is None:
        raise ValueError("Không lấy được id: dataset cần có thuộc tính .df")

    if not is_distributed():
        if len(df) != len(local_emb):
            raise ValueError(
                "Không lấy được id theo đúng thứ tự: dataset cần có thuộc tính .df "
                "và dataloader phải shuffle=False"
            )
        embeddings = _l2_normalize(local_emb)
        ids = df["id"].astype(str).to_numpy()
        subset = df["subset"].astype(str).to_numpy() if "subset" in df.columns else None
        sessions = df["session"].astype(str).to_numpy() if "session" in df.columns else None
        return {
            "ids": ids,
            "embeddings": embeddings,
            "subset": subset,
            "sessions": sessions,
        }

    sampler = getattr(dataloader, "sampler", None)
    if hasattr(sampler, "start") and hasattr(sampler, "length"):
        local_df = df.iloc[sampler.start : sampler.start + sampler.length]
    elif len(df) == len(local_emb):
        local_df = df
    else:
        raise ValueError(
            "gather_embeddings distributed cần sampler có start/length "
            "hoặc dataloader chưa bị shard"
        )
    if len(local_df) != len(local_emb):
        raise ValueError(
            f"Số embedding local ({len(local_emb)}) != số dòng df local ({len(local_df)})"
        )
    payload = {
        "n": len(local_emb),
        "ids": local_df["id"].astype(str).to_numpy(),
        "subset": local_df["subset"].astype(str).to_numpy()
        if "subset" in local_df.columns
        else None,
        "sessions": local_df["session"].astype(str).to_numpy()
        if "session" in local_df.columns
        else None,
    }
    gathered_meta = all_gather_objects(payload)
    gathered_emb = all_gather_padded_tensor(
        torch.from_numpy(local_emb.astype(np.float32))
    )
    active_idx = [r for r, p in enumerate(gathered_meta) if p.get("n", 0) > 0]
    if active_idx:
        embeddings = np.concatenate(
            [
                gathered_emb[r].detach().cpu().numpy().astype(np.float64)
                for r in active_idx
            ],
            axis=0,
        )
        embeddings = _l2_normalize(embeddings)
        ids = np.concatenate([gathered_meta[r]["ids"] for r in active_idx], axis=0)
        subset = (
            np.concatenate([gathered_meta[r]["subset"] for r in active_idx], axis=0)
            if all(gathered_meta[r]["subset"] is not None for r in active_idx)
            else None
        )
        sessions = (
            np.concatenate([gathered_meta[r]["sessions"] for r in active_idx], axis=0)
            if all(gathered_meta[r]["sessions"] is not None for r in active_idx)
            else None
        )
    else:
        embeddings = np.empty((0, 0), dtype=np.float64)
        ids = np.empty(0, dtype=str)
        subset = None
        sessions = None

    return {
        "ids": ids,
        "embeddings": embeddings,
        "subset": subset,
        "sessions": sessions,
    }


def _gallery_templates(gallery_ids, gallery_emb):
    """Gộp gallery theo id: mỗi id 1 template (mean + L2 normalize)."""
    gallery_ids = np.asarray(gallery_ids).astype(str)
    gallery_emb = _l2_normalize(np.asarray(gallery_emb, dtype=np.float64))

    unique_ids = np.unique(gallery_ids)
    templates = []
    for uid in unique_ids:
        v = gallery_emb[gallery_ids == uid]
        templates.append(_l2_normalize(v.mean(axis=0, keepdims=True))[0])
    return unique_ids, np.stack(templates, axis=0)


def _rank_ap_cmc(probe_emb, probe_ids, tpl_ids, tpl_emb):
    """Rank-1/5/10, mAP, CMC cho các probe có ID trong gallery."""
    sim = probe_emb @ tpl_emb.T  # [P, G]
    order = np.argsort(-sim, axis=1)
    ranked_ids = tpl_ids[order]

    ranks = []
    average_precisions = []

    for i, pid in enumerate(probe_ids):
        correct = ranked_ids[i] == pid
        if not np.any(correct):
            continue  # unknown probe, không tính identification

        matches = np.flatnonzero(correct)
        ranks.append(int(matches[0]) + 1)

        precision_at_k = np.cumsum(correct) / np.arange(1, len(correct) + 1)
        average_precisions.append(
            float(np.sum(precision_at_k * correct) / correct.sum())
        )

    n_gallery = len(tpl_ids)
    if len(ranks) == 0:
        cmc = np.zeros(n_gallery, dtype=np.float64)
        return {
            "rank1": float("nan"),
            "rank5": float("nan"),
            "rank10": float("nan"),
            "map": float("nan"),
            "cmc": cmc,
            "n_known_probes": 0,
        }

    ranks = np.asarray(ranks)
    cmc = np.array(
        [np.mean(ranks <= k) for k in range(1, n_gallery + 1)], dtype=np.float64
    )

    return {
        "rank1": float(cmc[0]),
        "rank5": float(cmc[min(4, len(cmc) - 1)]),
        "rank10": float(cmc[min(9, len(cmc) - 1)]),
        "map": float(np.mean(average_precisions)),
        "cmc": cmc,
        "n_known_probes": int(len(ranks)),
    }


def _verification(probe_emb, probe_ids, tpl_ids, tpl_emb, far_targets, use_evt=True):
    """Verification probe-gallery (mọi cặp, nhãn theo id)."""
    sim = probe_emb @ tpl_emb.T
    labels = probe_ids[:, None] == tpl_ids[None, :]

    genuine = sim[labels]
    impostor = sim[~labels]

    if len(genuine) == 0 or len(impostor) == 0:
        out = {
            "eer": float("nan"),
            "verification_auc": float("nan"),
        }
        for far in far_targets:
            out[far_key(far)] = float("nan")
        return out

    eer, _ = compute_eer(genuine, impostor)
    auc = compute_auc(genuine, impostor)

    out = {
        "eer": float(eer),
        "verification_auc": float(auc),
    }
    evt_fit = fit_gpd_tail(impostor) if use_evt else None
    for far in far_targets:
        tar, _, _ = tar_at_far(genuine, impostor, far, use_evt=use_evt, evt=evt_fit)
        out[far_key(far)] = float(tar)
    return out


def _dir_at_far(probe_emb, probe_ids, tpl_ids, tpl_emb, far_targets, use_evt=True):
    """Detection and Identification Rate tại các mức FAR.

    Ngưỡng được chọn từ phân bố impostor (probe-gallery khác ID); DIR là tỉ lệ
    probe đúng ID (known) được nhận đúng top-1 và vượt ngưỡng.
    """
    sim = probe_emb @ tpl_emb.T
    labels = probe_ids[:, None] == tpl_ids[None, :]
    impostor = sim[~labels]

    known_mask = np.isin(probe_ids, tpl_ids)
    n_known = int(known_mask.sum())

    top_idx = np.argmax(sim, axis=1)
    top_ids = tpl_ids[top_idx]
    top_scores = sim[np.arange(len(probe_ids)), top_idx]

    out = {}
    if n_known == 0 or len(impostor) == 0:
        for far in far_targets:
            out[f"dir_at_far_{far:.0e}".replace("e-0", "e-")] = float("nan")
        return out

    dummy_genuine = np.array([1.0], dtype=np.float64)
    evt_fit = fit_gpd_tail(impostor) if use_evt else None
    for far in far_targets:
        _, threshold, _ = tar_at_far(
            dummy_genuine, impostor, far, use_evt=use_evt, evt=evt_fit
        )
        correct = (top_ids == probe_ids) & (top_scores >= threshold)
        dir_value = float(np.sum(correct & known_mask) / n_known)
        out[f"dir_at_far_{far:.0e}".replace("e-0", "e-")] = dir_value

    return out


def _core_open_set(probe_ids, probe_emb, tpl_ids, tpl_emb, far_targets, use_evt=True):
    rank = _rank_ap_cmc(probe_emb, probe_ids, tpl_ids, tpl_emb)
    ver = _verification(probe_emb, probe_ids, tpl_ids, tpl_emb, far_targets, use_evt=use_evt)
    dir_metrics = _dir_at_far(
        probe_emb, probe_ids, tpl_ids, tpl_emb, far_targets, use_evt=use_evt
    )

    out = {
        "rank1": rank["rank1"],
        "rank5": rank["rank5"],
        "rank10": rank["rank10"],
        "map": rank["map"],
        "eer": ver["eer"],
        "verification_auc": ver["verification_auc"],
    }
    for far in far_targets:
        key = far_key(far)
        out[key] = ver[key]
    out.update(dir_metrics)
    out["_cmc"] = rank["cmc"]
    out["_n_known_probes"] = rank["n_known_probes"]
    return out


def compute_open_set_metrics(
    probe_data,
    gallery_data,
    far_targets=DEFAULT_FAR_TARGETS,
    n_boot=1000,
    seed=42,
    use_evt=True,
):
    """Tính open-set metrics từ dict của `gather_embeddings` (hoặc ids/embeddings)."""
    probe_ids = _to_numpy(probe_data["ids"]).astype(str).ravel()
    probe_emb = _l2_normalize(_to_numpy(probe_data["embeddings"]).astype(np.float64))

    gallery_ids = _to_numpy(gallery_data["ids"]).astype(str).ravel()
    gallery_emb = _to_numpy(gallery_data["embeddings"]).astype(np.float64)

    tpl_ids, tpl_emb = _gallery_templates(gallery_ids, gallery_emb)

    core = _core_open_set(
        probe_ids, probe_emb, tpl_ids, tpl_emb, far_targets, use_evt=use_evt
    )

    result = {
        "rank1": core["rank1"],
        "rank5": core["rank5"],
        "rank10": core["rank10"],
        "map": core["map"],
        "eer": core["eer"],
        "verification_auc": core["verification_auc"],
        "cmc": core["_cmc"].tolist(),
        "n_probe": int(len(probe_ids)),
        "n_probe_ids": int(len(np.unique(probe_ids))),
        "n_gallery_ids": int(len(tpl_ids)),
        "n_known_probes": int(core["_n_known_probes"]),
        "n_unknown_probes": int(len(probe_ids) - core["_n_known_probes"]),
    }
    for far in far_targets:
        key = far_key(far)
        result[key] = core[key]
        result[f"dir_at_far_{far:.0e}".replace("e-0", "e-")] = core[
            f"dir_at_far_{far:.0e}".replace("e-0", "e-")
        ]

    if n_boot and n_boot > 0:
        def stat_fn(indices):
            pids = probe_ids[indices]
            pemb = probe_emb[indices]
            out = _core_open_set(
                pids, pemb, tpl_ids, tpl_emb, far_targets, use_evt=False
            )
            # Chỉ lấy scalar cho CI
            return {
                k: v
                for k, v in out.items()
                if not k.startswith("_") and np.isscalar(v)
            }

        ci = bootstrap_ci(probe_ids, stat_fn, n_boot=n_boot, seed=seed)
        for key, bounds in ci.items():
            result[f"{key}_ci"] = bounds

    return result


def evaluate_open_set(
    model,
    probe_dataloader=None,
    gallery_dataloader=None,
    device=None,
    far_targets=DEFAULT_FAR_TARGETS,
    n_boot=1000,
    seed=42,
    use_evt=True,
    test_dataloader=None,
):
    """Wrapper: gather embedding rồi tính metric.

    Mặc định dùng `test_dataloader` (shuffle=False) và tách probe/gallery theo
    cột `subset` của test_set.csv. Vẫn hỗ trợ truyền riêng probe/gallery loader.
    """
    if test_dataloader is not None:
        data = gather_embeddings(test_dataloader, model, device)
        probe_data, gallery_data = split_open_set_data(data)
    elif probe_dataloader is not None and gallery_dataloader is not None:
        probe_data = gather_embeddings(probe_dataloader, model, device)
        gallery_data = gather_embeddings(gallery_dataloader, model, device)
    else:
        raise ValueError(
            "Cần truyền test_dataloader hoặc cả probe_dataloader và gallery_dataloader"
        )
    return compute_open_set_metrics(
        probe_data,
        gallery_data,
        far_targets=far_targets,
        n_boot=n_boot,
        seed=seed,
        use_evt=use_evt,
    )


def load_model_checkpoint(model, checkpoint_path, device="cpu"):
    """Load checkpoint (dict có `model_state_dict` hoặc state_dict thô)."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    else:
        state = checkpoint
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model


def evaluate_checkpoint(
    model,
    checkpoint_path,
    probe_dataloader=None,
    gallery_dataloader=None,
    device="cpu",
    test_dataloader=None,
    **kwargs,
):
    """Load checkpoint rồi đánh giá open-set (dùng cho model đã train sẵn)."""
    model = load_model_checkpoint(model, checkpoint_path, device)
    return evaluate_open_set(
        model,
        probe_dataloader=probe_dataloader,
        gallery_dataloader=gallery_dataloader,
        device=device,
        test_dataloader=test_dataloader,
        **kwargs,
    )
