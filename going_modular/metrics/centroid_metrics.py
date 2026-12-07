import torch
import numpy as np

# Đặt seed toàn cục
seed = 42
torch.manual_seed(seed)

from .roc_auc import gather_data


def _compute_from_data(data):
    all_ids = data['all_ids']
    all_embeddings = data['all_embeddings']

    all_ids = all_ids.cpu() if torch.is_tensor(all_ids) else all_ids
    all_embeddings = all_embeddings.cpu() if torch.is_tensor(all_embeddings) else all_embeddings
    all_embeddings = torch.nn.functional.normalize(all_embeddings, p=2, dim=1)

    unique_ids = torch.unique(all_ids)
    centroids = {}
    for uid in unique_ids:
        mask = all_ids == uid
        centroid = all_embeddings[mask].mean(dim=0)
        centroid = torch.nn.functional.normalize(centroid, p=2, dim=0)
        centroids[uid.item()] = centroid

    margins = []
    for i in range(len(all_ids)):
        uid = all_ids[i].item()
        emb = all_embeddings[i]
        s_plus = torch.dot(emb, centroids[uid]).item()

        s_minus = -1.0
        for other_uid, other_centroid in centroids.items():
            if other_uid == uid:
                continue
            sim = torch.dot(emb, other_centroid).item()
            if sim > s_minus:
                s_minus = sim

        margins.append(s_plus - s_minus)

    margins = np.array(margins)
    centroid_margin = float(margins.mean())
    centroid_j = float(margins.mean() / (margins.std() + 1e-8))

    return {
        'centroid_margin': centroid_margin,
        'centroid_j': centroid_j,
    }


def compute_centroid_metrics(dataloader_or_data, model=None, device=None):
    """Nhận dataloader (gather internally) hoặc data dict đã gather."""
    if isinstance(dataloader_or_data, dict):
        data = dataloader_or_data
    else:
        data = gather_data(dataloader_or_data, model, device)
    return _compute_from_data(data)
