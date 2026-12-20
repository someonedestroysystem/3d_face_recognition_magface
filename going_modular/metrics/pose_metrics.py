import numpy as np

POSE_AXIS_NAMES = ("yaw", "pitch", "roll")


def compute_pose_metrics(data):
    pred = data.get("pose_reg_pred")
    true = data.get("pose_reg_true")
    if pred is None or true is None:
        return None
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    if pred.size == 0 or true.size == 0 or pred.shape != true.shape:
        return None
    if pred.ndim != 2 or pred.shape[1] != 3:
        return None

    err = np.abs(pred - true)
    metrics = {
        "pose_n_samples": int(pred.shape[0]),
        "pose_mae": float(err.mean()),
        "pose_within_5deg": float((err.max(axis=1) <= 5.0).mean()),
        "pose_within_10deg": float((err.max(axis=1) <= 10.0).mean()),
    }
    for i, axis in enumerate(POSE_AXIS_NAMES):
        metrics[f"pose_mae_{axis}"] = float(err[:, i].mean())
        if (
            np.std(true[:, i]) > 1e-8
            and np.std(pred[:, i]) > 1e-8
            and true.shape[0] >= 2
        ):
            metrics[f"pose_pearson_{axis}"] = float(
                np.corrcoef(true[:, i], pred[:, i])[0, 1]
            )
        else:
            metrics[f"pose_pearson_{axis}"] = float("nan")
    return metrics
