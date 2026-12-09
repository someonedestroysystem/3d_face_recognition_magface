import numpy as np
import torch
from sklearn.metrics import roc_auc_score

# Đặt seed toàn cục
seed = 42
torch.manual_seed(seed)


ATTR_NAMES = ["gender", "spectacles", "facial_hair", "pose", "emotion"]


def gather_data(dataloader, model, device):
    """Duyệt dataloader MỘT LẦN, thu thập id, embedding và prediction các task phụ."""
    model.eval()

    # Dữ liệu cũ (giữ để tương thích ngược)
    all_labels_attr = {a: [] for a in ATTR_NAMES}
    all_preds_attr = {a: [] for a in ATTR_NAMES}

    # Dữ liệu mới cho AUROC one-vs-rest chuẩn
    all_probs_attr = {a: [] for a in ATTR_NAMES}
    all_true_attr = {a: [] for a in ATTR_NAMES}

    embeddings_list = []

    with torch.no_grad():
        for batch in dataloader:
            images, y = batch
            id_, gender, spectacles, facial_hair, pose, emotion = (
                y[:, 0], y[:, 1], y[:, 2], y[:, 3], y[:, 4], y[:, 5]
            )
            images = images.to(device)
            x_id, x_gender, x_pose, x_emotion, x_facial_hair, x_spectacles = model.get_result(images)

            embeddings_list.append((id_, x_id))

            label_map = {
                "gender": gender,
                "spectacles": spectacles,
                "facial_hair": facial_hair,
                "pose": pose,
                "emotion": emotion,
            }
            logits_map = {
                "gender": x_gender,
                "spectacles": x_spectacles,
                "facial_hair": x_facial_hair,
                "pose": x_pose,
                "emotion": x_emotion,
            }

            for attr in ATTR_NAMES:
                y_attr = label_map[attr].to(device)
                probs = torch.softmax(logits_map[attr], dim=1)

                # Mới: lưu toàn bộ phân bố xác suất + nhãn thật
                all_probs_attr[attr].append(probs.cpu().numpy())
                all_true_attr[attr].append(y_attr.cpu().numpy())

                # Cũ: correctness vs confidence (giữ tương thích)
                predicted_classes = probs.argmax(dim=1)
                all_labels_attr[attr].append(
                    (predicted_classes == y_attr).int().cpu().numpy()
                )
                all_preds_attr[attr].append(
                    torch.gather(probs, 1, y_attr.unsqueeze(1).long())
                    .squeeze(1)
                    .cpu()
                    .numpy()
                )

    for attr in ATTR_NAMES:
        all_labels_attr[attr] = np.concatenate(all_labels_attr[attr])
        all_preds_attr[attr] = np.concatenate(all_preds_attr[attr])
        all_probs_attr[attr] = np.concatenate(all_probs_attr[attr], axis=0)
        all_true_attr[attr] = np.concatenate(all_true_attr[attr], axis=0)

    all_ids = torch.cat([x[0] for x in embeddings_list], dim=0)
    all_embeddings = torch.cat([x[1] for x in embeddings_list], dim=0)

    return {
        "all_ids": all_ids,
        "all_embeddings": all_embeddings,
        "attr_labels": all_labels_attr,
        "attr_preds": all_preds_attr,
        "attr_probs": all_probs_attr,
        "attr_true": all_true_attr,
    }


def _safe_attribute_auroc(y_true, y_prob):
    """AUROC one-vs-rest (macro) cho bài toán phân loại thuộc tính.

    - Binary: dùng xác suất lớp 1.
    - Multi-class: one-vs-rest, macro average trên các lớp có mặt.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    present = np.unique(y_true)
    if len(present) < 2:
        return float("nan")

    try:
        if y_prob.ndim == 2 and y_prob.shape[1] == 2:
            return float(roc_auc_score(y_true, y_prob[:, 1]))

        if y_prob.ndim == 2 and y_prob.shape[1] > 2:
            # One-vs-rest thủ công trên các lớp CÓ MẶT trong y_true.
            # Không dùng roc_auc_score(multi_class='ovr', labels=present) vì khi
            # test thiếu 1 lớp (ví dụ Pose chỉ có 0,1 nhưng model vẫn có lớp 2),
            # các cột được chọn không còn cộng lại bằng 1 -> sklearn báo lỗi -> nan.
            aucs = []
            for cls in present:
                cls = int(cls)
                if cls >= y_prob.shape[1]:
                    continue
                y_bin = (y_true == cls).astype(int)
                if y_bin.min() == y_bin.max():
                    continue  # lớp này không có cả positive lẫn negative
                aucs.append(float(roc_auc_score(y_bin, y_prob[:, cls])))

            if len(aucs) == 0:
                return float("nan")
            return float(np.mean(aucs))
    except Exception:
        return float("nan")

    return float("nan")


def _safe_attribute_accuracy(y_true, y_prob):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)
    if len(y_true) == 0:
        return float("nan")
    return float(np.mean(np.argmax(y_prob, axis=1) == y_true))


def compute_auc_from_data(data):
    all_ids = data["all_ids"]
    all_embeddings = data["all_embeddings"]

    all_labels = {k: v.copy() for k, v in data["attr_labels"].items()}
    all_preds = {k: v.copy() for k, v in data["attr_preds"].items()}

    all_embeddings_norm = all_embeddings / all_embeddings.norm(p=2, dim=1, keepdim=True)
    euclidean_distances = torch.cdist(all_embeddings, all_embeddings, p=2)
    cosine_similarities = torch.mm(all_embeddings_norm, all_embeddings_norm.t())

    labels = (all_ids.unsqueeze(1) == all_ids.unsqueeze(0)).int()

    triu = torch.triu(torch.ones_like(labels), diagonal=1) == 1
    euclidean_scores = euclidean_distances[triu].cpu().numpy()
    euclidean_labels = labels[triu].cpu().numpy()
    cosine_scores = cosine_similarities[triu].cpu().numpy()
    cosine_labels = labels[triu].cpu().numpy()

    all_labels["id_euclidean"] = 1 - np.array(euclidean_labels)
    all_preds["id_euclidean"] = np.array(euclidean_scores)
    all_labels["id_cosine"] = np.array(cosine_labels)
    all_preds["id_cosine"] = np.array(cosine_scores)

    auc_scores = {}

    # --- Thuộc tính: AUROC one-vs-rest chuẩn nếu có dữ liệu mới ---
    if "attr_probs" in data and "attr_true" in data:
        for attr in ATTR_NAMES:
            auc_scores[attr] = _safe_attribute_auroc(
                data["attr_true"][attr], data["attr_probs"][attr]
            )
            auc_scores[f"{attr}_acc"] = _safe_attribute_accuracy(
                data["attr_true"][attr], data["attr_probs"][attr]
            )
    else:
        # Tương thích ngược với dữ liệu cũ (correctness vs confidence)
        for task in all_labels:
            unique_classes = np.unique(all_labels[task])
            if len(unique_classes) < 2:
                auc_scores[task] = 1
            else:
                auc_scores[task] = roc_auc_score(all_labels[task], all_preds[task])

    # --- ID verification AUC ---
    for task in ["id_euclidean", "id_cosine"]:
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
