import torch
import numpy as np
from sklearn.metrics import roc_auc_score

# Đặt seed toàn cục
seed = 42
torch.manual_seed(seed)


def gather_data(dataloader, model, device):
    """Duyệt dataloader MỘT LẦN, thu thập id, embedding và prediction của các task phụ."""
    model.eval()
    attr_names = ['gender', 'spectacles', 'facial_hair', 'pose', 'emotion']
    all_labels_attr = {a: [] for a in attr_names}
    all_preds_attr = {a: [] for a in attr_names}
    embeddings_list = []

    with torch.no_grad():
        for batch in dataloader:
            images, y = batch
            id, gender, spectacles, facial_hair, pose, emotion = (
                y[:, 0], y[:, 1], y[:, 2], y[:, 3], y[:, 4], y[:, 5]
            )
            images = images.to(device)
            x_id, x_gender, x_pose, x_emotion, x_facial_hair, x_spectacles = model.get_result(images)

            embeddings_list.append((id, x_id))

            label_map = {
                'gender': gender, 'spectacles': spectacles, 'facial_hair': facial_hair,
                'pose': pose, 'emotion': emotion,
            }
            pred_map = {
                'gender': torch.softmax(x_gender, dim=1),
                'spectacles': torch.softmax(x_spectacles, dim=1),
                'facial_hair': torch.softmax(x_facial_hair, dim=1),
                'pose': torch.softmax(x_pose, dim=1),
                'emotion': torch.softmax(x_emotion, dim=1),
            }
            for attr in attr_names:
                y_attr = label_map[attr].to(device)
                x_attr = pred_map[attr]
                probs, predicted_classes = torch.max(x_attr, dim=1)
                y_dev = y_attr.to(predicted_classes.device)
                all_labels_attr[attr].append((predicted_classes == y_dev).int().cpu().numpy())
                all_preds_attr[attr].append(
                    torch.gather(x_attr, 1, y_attr.unsqueeze(1).long()).squeeze(1).cpu().numpy()
                )

    for attr in attr_names:
        all_labels_attr[attr] = np.concatenate(all_labels_attr[attr])
        all_preds_attr[attr] = np.concatenate(all_preds_attr[attr])

    all_ids = torch.cat([x[0] for x in embeddings_list], dim=0)
    all_embeddings = torch.cat([x[1] for x in embeddings_list], dim=0)

    return {
        'all_ids': all_ids,
        'all_embeddings': all_embeddings,
        'attr_labels': all_labels_attr,
        'attr_preds': all_preds_attr,
    }


def compute_auc_from_data(data):
    """Tính AUC từ dữ liệu đã thu thập (không duyệt lại dataloader)."""
    all_ids = data['all_ids']
    all_embeddings = data['all_embeddings']
    all_labels = {k: v.copy() for k, v in data['attr_labels'].items()}
    all_preds = {k: v.copy() for k, v in data['attr_preds'].items()}

    all_embeddings_norm = all_embeddings / all_embeddings.norm(p=2, dim=1, keepdim=True)
    euclidean_distances = torch.cdist(all_embeddings, all_embeddings, p=2)
    cosine_similarities = torch.mm(all_embeddings_norm, all_embeddings_norm.t())

    labels = (all_ids.unsqueeze(1) == all_ids.unsqueeze(0)).int()

    euclidean_scores = euclidean_distances[torch.triu(torch.ones_like(labels), diagonal=1) == 1].cpu().numpy()
    euclidean_labels = labels[torch.triu(torch.ones_like(labels), diagonal=1) == 1].cpu().numpy()
    cosine_scores = cosine_similarities[torch.triu(torch.ones_like(labels), diagonal=1) == 1].cpu().numpy()
    cosine_labels = labels[torch.triu(torch.ones_like(labels), diagonal=1) == 1].cpu().numpy()

    all_labels['id_euclidean'] = 1 - np.array(euclidean_labels)
    all_preds['id_euclidean'] = np.array(euclidean_scores)
    all_labels['id_cosine'] = np.array(cosine_labels)
    all_preds['id_cosine'] = np.array(cosine_scores)

    auc_scores = {}
    for task in all_labels:
        unique_classes = np.unique(all_labels[task])
        if len(unique_classes) < 2:
            auc_scores[task] = 1
        else:
            auc_scores[task] = roc_auc_score(all_labels[task], all_preds[task])

    return auc_scores


def compute_auc(dataloader, model, device):
    """Wrapper: gather + compute (giữ backward compat)."""
    data = gather_data(dataloader, model, device)
    return compute_auc_from_data(data)
