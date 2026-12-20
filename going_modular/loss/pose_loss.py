import torch
import torch.nn as nn
import torch.nn.functional as F


class PoseRegressionLoss(nn.Module):
    def __init__(
        self,
        scale: float = 90.0,
        loss_type: str = "smooth_l1",
        beta: float = 1.0,
        mask_max_deg: float = None,
    ):
        super().__init__()
        self.scale = float(scale)
        self.loss_type = str(loss_type or "smooth_l1").lower()
        if self.loss_type not in ("smooth_l1", "l1", "huber"):
            raise ValueError(
                f"pose_loss phải là smooth_l1/l1/huber, nhận được: {loss_type}"
            )
        self.beta = float(beta)
        self.mask_max_deg = None if mask_max_deg is None else float(mask_max_deg)

    def forward(self, y_pred, y_true):
        pred_norm = y_pred.float()
        target_deg = y_true.float().to(pred_norm.device)
        valid = torch.isfinite(target_deg).all(dim=1)
        if self.mask_max_deg is not None:
            valid = valid & (
                target_deg.abs().max(dim=1).values <= self.mask_max_deg
            )
        if not valid.any():
            return pred_norm.sum() * 0.0

        pred_norm = pred_norm[valid]
        target_norm = target_deg[valid] / self.scale
        beta_norm = self.beta / self.scale
        if self.loss_type == "l1":
            return F.l1_loss(pred_norm, target_norm)
        if self.loss_type == "huber":
            return F.huber_loss(pred_norm, target_norm, delta=beta_norm)
        return F.smooth_l1_loss(pred_norm, target_norm, beta=beta_norm)
