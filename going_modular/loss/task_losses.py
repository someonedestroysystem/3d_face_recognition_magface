from .focalloss.FocalLoss import FocalLoss


def build_focal_task_losses():
    return (
        FocalLoss(alpha_weights={0: 0.916, 1: 0.084}, gamma_weights={0: 2, 1: 0}, num_classes=2),
        FocalLoss(alpha_weights={0: 0.28, 1: 0.72}, gamma_weights={0: 0, 1: 1}, num_classes=2),
        FocalLoss(alpha_weights={0: 0.3, 1: 0.7}, gamma_weights={0: 0, 1: 1}, num_classes=2),
        FocalLoss(alpha_weights={0: 0.114, 1: 0.886}, gamma_weights={0: 2, 1: 2}, num_classes=2),
        FocalLoss(alpha_weights={0: 0.232, 1: 0.768}, gamma_weights={0: 0, 1: 1}, num_classes=2),
    )
