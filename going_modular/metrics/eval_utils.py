import numpy as np
import torch

from ..utils.gpu import all_gather_objects, all_gather_padded_tensor, is_distributed

ATTR_NAMES = ["gender", "spectacles", "facial_hair", "pose", "emotion"]


def _new_attr_store():
    return {
        "embeddings": [],
        "labels": {a: [] for a in ATTR_NAMES},
        "preds": {a: [] for a in ATTR_NAMES},
        "probs": {a: [] for a in ATTR_NAMES},
        "true": {a: [] for a in ATTR_NAMES},
    }


def _collect_attrs(result, y, store):
    (
        x_id,
        x_gender,
        x_pose,
        x_emotion,
        x_facial_hair,
        x_spectacles,
    ) = result
    id_ = y[:, 0].detach().cpu()
    store["embeddings"].append((id_, x_id.detach()))

    label_map = {
        "gender": y[:, 1],
        "spectacles": y[:, 2],
        "facial_hair": y[:, 3],
        "pose": y[:, 4],
        "emotion": y[:, 5],
    }
    logits_map = {
        "gender": x_gender,
        "spectacles": x_spectacles,
        "facial_hair": x_facial_hair,
        "pose": x_pose,
        "emotion": x_emotion,
    }
    for attr in ATTR_NAMES:
        y_attr = label_map[attr].to(torch.long)
        probs = torch.softmax(logits_map[attr], dim=1)
        store["probs"][attr].append(probs.detach().cpu().numpy())
        store["true"][attr].append(y_attr.detach().cpu().numpy())
        predicted = probs.argmax(dim=1)
        store["labels"][attr].append(
            (predicted == y_attr).int().detach().cpu().numpy()
        )
        store["preds"][attr].append(
            torch.gather(probs, 1, y_attr.unsqueeze(1))
            .squeeze(1)
            .detach()
            .cpu()
            .numpy()
        )


def finalize_eval_data(store, device):
    embeddings_list = store["embeddings"]
    labels_attr = store["labels"]
    preds_attr = store["preds"]
    probs_attr = store["probs"]
    true_attr = store["true"]

    local_ids = (
        torch.cat([x[0].reshape(-1) for x in embeddings_list], dim=0).long()
        if embeddings_list
        else torch.empty(0, dtype=torch.long)
    )
    local_emb = (
        torch.cat([x[1] for x in embeddings_list], dim=0).detach()
        if embeddings_list
        else torch.empty((0, 0), dtype=torch.float32)
    )
    local_attrs = {}
    for attr in ATTR_NAMES:
        local_attrs[f"{attr}_labels"] = (
            np.concatenate(labels_attr[attr]) if labels_attr[attr] else np.empty(0)
        )
        local_attrs[f"{attr}_preds"] = (
            np.concatenate(preds_attr[attr]) if preds_attr[attr] else np.empty(0)
        )
        local_attrs[f"{attr}_probs"] = (
            np.concatenate(probs_attr[attr], axis=0)
            if probs_attr[attr]
            else np.empty((0, 0))
        )
        local_attrs[f"{attr}_true"] = (
            np.concatenate(true_attr[attr], axis=0) if true_attr[attr] else np.empty(0)
        )
    n_local = int(local_ids.numel())

    if not is_distributed():
        return {
            "all_ids": local_ids,
            "all_embeddings": local_emb.to(device),
            "attr_labels": {
                attr: local_attrs[f"{attr}_labels"] for attr in ATTR_NAMES
            },
            "attr_preds": {
                attr: local_attrs[f"{attr}_preds"] for attr in ATTR_NAMES
            },
            "attr_probs": {
                attr: local_attrs[f"{attr}_probs"] for attr in ATTR_NAMES
            },
            "attr_true": {
                attr: local_attrs[f"{attr}_true"] for attr in ATTR_NAMES
            },
        }

    gathered_ids = all_gather_padded_tensor(local_ids)
    gathered_emb = all_gather_padded_tensor(local_emb)
    all_ids = torch.cat(gathered_ids, dim=0).long().detach().cpu()
    all_embeddings = torch.cat(gathered_emb, dim=0).detach().to(device)

    payload = {"n": n_local, "attrs": local_attrs}
    gathered = all_gather_objects(payload)
    active = [p for p in gathered if p.get("n", 0) > 0]
    if active:
        merged = {}
        for attr in ATTR_NAMES:
            merged[f"{attr}_labels"] = np.concatenate(
                [p["attrs"][f"{attr}_labels"] for p in active]
            )
            merged[f"{attr}_preds"] = np.concatenate(
                [p["attrs"][f"{attr}_preds"] for p in active]
            )
            merged[f"{attr}_probs"] = np.concatenate(
                [p["attrs"][f"{attr}_probs"] for p in active], axis=0
            )
            merged[f"{attr}_true"] = np.concatenate(
                [p["attrs"][f"{attr}_true"] for p in active], axis=0
            )
    else:
        merged = {}
        for attr in ATTR_NAMES:
            merged[f"{attr}_labels"] = np.empty(0)
            merged[f"{attr}_preds"] = np.empty(0)
            merged[f"{attr}_probs"] = np.empty((0, 0))
            merged[f"{attr}_true"] = np.empty(0)

    return {
        "all_ids": all_ids,
        "all_embeddings": all_embeddings,
        "attr_labels": {attr: merged[f"{attr}_labels"] for attr in ATTR_NAMES},
        "attr_preds": {attr: merged[f"{attr}_preds"] for attr in ATTR_NAMES},
        "attr_probs": {attr: merged[f"{attr}_probs"] for attr in ATTR_NAMES},
        "attr_true": {attr: merged[f"{attr}_true"] for attr in ATTR_NAMES},
    }


def _forward_eval(model, images):
    if hasattr(model, "forward_eval"):
        return model.forward_eval(images)
    logits = model(images)
    result = model.get_result(images)
    return logits, result


def evaluate_dataloader(
    dataloader,
    model,
    device,
    criterion=None,
    collect_attrs=True,
):
    model.eval()
    store = _new_attr_store() if collect_attrs else None
    loss_sums = None
    total_samples = 0

    with torch.no_grad():
        for batch in dataloader:
            images, y = batch
            images = images.to(device, non_blocking=True)
            y_dev = y.to(device, non_blocking=True)
            bs = int(images.size(0))
            total_samples += bs

            if criterion is None and hasattr(model, "get_result"):
                result = model.get_result(images)
            else:
                logits, result = _forward_eval(model, images)
                if criterion is not None:
                    outs = criterion(logits, y_dev)
                    vals = [float(t.detach().item()) for t in outs[2:]]
                    if loss_sums is None:
                        loss_sums = [0.0] * len(vals)
                    for i, v in enumerate(vals):
                        loss_sums[i] += v * bs

            if collect_attrs:
                _collect_attrs(result, y_dev, store)

    losses = ()
    if criterion is not None:
        if is_distributed():
            gathered = all_gather_objects(
                {"loss_sums": loss_sums, "n": int(total_samples)}
            )
            max_len = max(
                (len(p["loss_sums"]) for p in gathered if p["loss_sums"]),
                default=0,
            )
            merged = [0.0] * max_len
            total = 0.0
            for p in gathered:
                total += float(p["n"])
                if p["loss_sums"]:
                    for i, v in enumerate(p["loss_sums"]):
                        merged[i] += float(v)
            sums = merged + [total]
        else:
            sums = list(loss_sums or []) + [float(total_samples)]
        total = sums[-1] or 1.0
        losses = tuple(v / total for v in sums[:-1])

    data = finalize_eval_data(store, device) if collect_attrs else None
    return losses, data
