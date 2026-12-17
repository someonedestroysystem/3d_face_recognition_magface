import torch
import shutil
from termcolor import cprint
import os
import numpy as np

# Đặt seed toàn cục
seed = 42
torch.manual_seed(seed)


def _to_builtin(value):
    """Chuyển numpy scalar/array, torch scalar về kiểu Python an toàn cho weights_only=True."""
    if isinstance(value, dict):
        return {k: _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if value is None or type(value) in (str, int, float, bool):
        return value
    if torch.is_tensor(value):
        return value.item() if value.numel() == 1 else value.tolist()
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            pass
    return value


class ModelCheckpoint:
    def __init__(self, output_dir, save_freq=1, verbose=1):
        """
        Args:
            output_dir (str): Thư mục lưu checkpoint.
            save_freq (int): Tần suất lưu checkpoint (ví dụ: save_freq=5 nghĩa là cứ 5 epoch lưu 1 lần).
            verbose (int): Mức độ in log.
        """
        self.output_dir = output_dir
        self.save_freq = save_freq
        self.verbose = verbose

        os.makedirs(self.output_dir, exist_ok=True)
        self.last_path = os.path.join(self.output_dir, "last_model.pth")
        self.loaded_scheduler_state = False

    def __call__(self, model, optimizer, epoch, metrics=None, scheduler=None):
        """
        epoch: Epoch hiện tại, đánh số từ 1 (theo convention hiển thị).
        """
        # Chỉ lưu checkpoint nếu đạt tần suất yêu cầu hoặc là epoch cuối (nếu cần)
        if epoch % self.save_freq != 0:
            return

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": _to_builtin(metrics),
        }

        if scheduler is not None:
            state["scheduler_state_dict"] = scheduler.state_dict()

        torch.save(state, self.last_path)

        if self.verbose:
            cprint(f"Saved checkpoint: epoch {epoch}", "cyan")

    def load_checkpoint(
        self,
        model,
        optimizer=None,
        scheduler=None,
        checkpoint_path=None,
        map_location="cpu",
        strict=True,
        rebuild_scheduler_if_missing=True,
    ):
        """
        Resume từ last_model.pth.
        Trả về:
            start_epoch: epoch hiển thị đã lưu (1-based). Truyền trực tiếp giá trị này
            vào `fit(start_epoch=...)` vì fit dùng range(start_epoch, epochs).

        Nếu checkpoint cũ không có `scheduler_state_dict`, scheduler sẽ được
        fast-forward bằng cách replay `scheduler.step(e)` cho e = 0..saved_epoch-1.
        """
        path = checkpoint_path or self.last_path

        if not os.path.isfile(path):
            if self.verbose:
                cprint(f"No checkpoint found: {path}", "red")
            return 0

        checkpoint = torch.load(
            path,
            map_location=map_location,
            weights_only=True
        )

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=strict
        )

        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

            # optimizer.load_state_dict cast state về device của parameter hiện tại.
            # Đồng bộ lại theo device của model để tránh lệch device khi resume.
            model_device = next(model.parameters()).device
            for state in optimizer.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v):
                        state[k] = v.to(model_device)

        saved_epoch_display = checkpoint.get("epoch", 0)

        if scheduler is not None:
            if "scheduler_state_dict" in checkpoint:
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                self.loaded_scheduler_state = True
            else:
                self.loaded_scheduler_state = False
                if rebuild_scheduler_if_missing:
                    # fit gọi scheduler.step(e) sau epoch e (0-based).
                    # Checkpoint lưu epoch hiển thị (1-based) => replay e = 0..saved-1.
                    for e in range(int(saved_epoch_display)):
                        scheduler.step(e)
                    if self.verbose:
                        cprint(
                            f"Rebuilt scheduler state by replaying "
                            f"{saved_epoch_display} steps.",
                            "yellow",
                        )
                elif self.verbose:
                    cprint("Warning: No scheduler state in checkpoint.", "yellow")

        if self.verbose:
            cprint(f"Loaded checkpoint: {path}", "cyan")
            cprint(f"Resuming training after epoch {saved_epoch_display}", "cyan")

        return saved_epoch_display