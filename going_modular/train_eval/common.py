import math
import os

import torch
import torch.distributed as dist
from torch.nn import Module
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from ..metrics.centroid_metrics import compute_centroid_metrics
from ..metrics.eval_utils import evaluate_dataloader
from ..metrics.open_set import evaluate_open_set
from ..metrics.pose_metrics import compute_pose_metrics
from ..metrics.roc_auc import compute_auc, compute_auc_from_data, gather_data
from ..utils.ModelCheckPoint import ModelCheckpoint
from ..utils.MultiMetricEarlyStopping import MultiMetricEarlyStopping
from ..utils.gpu import (
    broadcast_object,
    get_rank,
    get_world_size,
    is_distributed,
    unwrap_model,
)
from ..utils.metrics import ProgressMeter


class _NoOpWriter:
    def add_scalar(self, *args, **kwargs):
        pass

    def add_scalars(self, *args, **kwargs):
        pass

    def close(self):
        pass


def train_epoch(
    train_dataloader: DataLoader,
    model: Module,
    criterion: Module,
    optimizer: Optimizer,
    device: str,
    loss_scale: float = 1.0,
):
    model.to(device)
    model.train()

    train_loss = 0.0
    sub_loss_sums = None

    for X, y in train_dataloader:
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(X)

        outputs = criterion(logits, y)
        total_loss, sub_losses = outputs[0], outputs[1:]
        if sub_loss_sums is None:
            sub_loss_sums = [0.0] * len(sub_losses)

        (total_loss * loss_scale).backward()

        if hasattr(optimizer, "state"):
            for state in optimizer.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v) and v.device != torch.device(device):
                        state[k] = v.to(device)

        optimizer.step()

        train_loss += total_loss.item()
        for i, loss_value in enumerate(sub_losses):
            sub_loss_sums[i] += loss_value.item()

    num_batches = len(train_dataloader)
    return (
        train_loss / num_batches,
        *(value / num_batches for value in sub_loss_sums),
    )


def fit(
    conf: dict,
    start_epoch: int,
    model: Module,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    test_dataloader: DataLoader,
    train_eval_dataloader: DataLoader,
    criterion: Module,
    optimizer: Optimizer,
    scheduler,
    early_stopping: MultiMetricEarlyStopping,
    model_checkpoint: ModelCheckpoint,
    open_set_kwargs: dict = None,
    loss_names: list = None,
):
    if loss_names is None:
        raise ValueError("loss_names là bắt buộc")

    distributed = is_distributed()
    rank = get_rank() if distributed else 0
    is_main = rank == 0
    base_model = unwrap_model(model)
    log_dir = os.path.abspath(conf['experiment_dir'] + '/logs')
    writer = SummaryWriter(log_dir=log_dir) if is_main else _NoOpWriter()
    device = conf['device']
    open_set_kwargs = open_set_kwargs or {}
    if val_dataloader is None:
        print("[warn] Không truyền val_dataloader, dùng test_dataloader làm validation (hành vi cũ).")
        val_dataloader = test_dataloader
    if train_eval_dataloader is None:
        train_eval_dataloader = train_dataloader

    best_metric_key = conf.get('best_metric')
    if best_metric_key is None:
        if early_stopping is not None and early_stopping.monitor_keys:
            best_metric_key = early_stopping.monitor_keys[0]
        else:
            best_metric_key = 'verification_auc'
    best_metric_mode = conf.get(
        'best_metric_mode',
        'min' if best_metric_key in ('eer', 'loss') else 'max',
    )
    best_metric_value = -float('inf') if best_metric_mode == 'max' else float('inf')
    best_epoch = None
    best_checkpoint_path = os.path.join(conf['experiment_dir'], 'best_model.pth')

    base_model.to(device)
    if hasattr(optimizer, "state"):
        for state in optimizer.state.values():
            for k, v in state.items():
                if torch.is_tensor(v):
                    state[k] = v.to(device)

    auc_names = ('gender', 'spectacles', 'facial_hair', 'pose', 'emotion', 'id_cosine', 'id_euclidean')
    val_loss_names = loss_names[1:]

    for epoch in range(start_epoch, conf['epochs']):
        sampler = getattr(train_dataloader, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        loss_scale = float(conf.get("ddp_loss_scale", 1.0))
        train_values = train_epoch(
            train_dataloader, model, criterion, optimizer, device, loss_scale=loss_scale
        )
        train_loss = train_values[0]
        train_loss_map = dict(zip(loss_names, train_values[1:]))

        val_loss_values, val_data = evaluate_dataloader(
            val_dataloader, base_model, device, criterion=criterion, collect_attrs=True
        )
        val_loss_map = dict(zip(val_loss_names, val_loss_values))
        train_auc = compute_auc(train_eval_dataloader, base_model, device)
        early_stop = False

        if is_main:
            val_auc = compute_auc_from_data(val_data)
            val_centroid = compute_centroid_metrics(val_data, n_boot=0)
            val_pose = compute_pose_metrics(val_data)

            writer.add_scalar('Loss/train', train_loss, epoch + 1)
            for name in val_loss_names:
                writer.add_scalars(
                    main_tag=f'Loss/{name}',
                    tag_scalar_dict={'train': train_loss_map[name], 'val': val_loss_map[name]},
                    global_step=epoch + 1,
                )
            for name in auc_names:
                train_val = train_auc.get(name) if train_auc else None
                val_val = val_auc.get(name)
                if train_val is None or val_val is None:
                    continue
                if math.isnan(float(train_val)) or math.isnan(float(val_val)):
                    continue
                tag = {'id_cosine': 'cosine', 'id_euclidean': 'euclidean'}.get(name, name)
                writer.add_scalars(
                    main_tag=f'AUC/{tag}',
                    tag_scalar_dict={'train': train_val, 'val': val_val},
                    global_step=epoch + 1,
                )
            writer.add_scalar('Centroid/margin', val_centroid['centroid_margin'], global_step=epoch + 1)
            writer.add_scalar('Centroid/d_prime', val_centroid['d_prime'], global_step=epoch + 1)
            writer.add_scalar('Centroid/fisher_ratio', val_centroid['fisher_ratio'], global_step=epoch + 1)
            writer.add_scalar('Verification/eer', val_centroid['eer'], global_step=epoch + 1)
            writer.add_scalar('Verification/auc', val_centroid['verification_auc'], global_step=epoch + 1)
            for tar_key in ('tar_at_far_1e-2', 'tar_at_far_1e-3', 'tar_at_far_1e-4'):
                if tar_key in val_centroid:
                    writer.add_scalar(f'EVT/{tar_key}', val_centroid[tar_key], global_step=epoch + 1)

            if val_pose is not None:
                for key, value in val_pose.items():
                    if key != 'pose_n_samples' and not math.isnan(float(value)):
                        writer.add_scalar(f'Pose/{key}', value, global_step=epoch + 1)
                print(
                    f"  pose val: MAE={val_pose['pose_mae']:.3f}deg "
                    f"within5={val_pose['pose_within_5deg']:.3f} "
                    f"within10={val_pose['pose_within_10deg']:.3f}"
                )

            train_metrics = {
                "loss": train_loss,
                **{f"loss_{name}": train_loss_map[name] for name in loss_names},
            }
            for name in auc_names:
                value = train_auc.get(name) if train_auc else None
                if value is not None and not math.isnan(float(value)):
                    train_metrics[f"auc_{name}"] = value

            val_metrics = {
                **{f"loss_{name}": val_loss_map[name] for name in val_loss_names},
                "centroid_margin": val_centroid['centroid_margin'],
                "d_prime": val_centroid['d_prime'],
                "fisher_ratio": val_centroid['fisher_ratio'],
                "eer": val_centroid['eer'],
                "verification_auc": val_centroid['verification_auc'],
                "tar_at_far_1e-2": val_centroid.get('tar_at_far_1e-2'),
                "tar_at_far_1e-3": val_centroid.get('tar_at_far_1e-3'),
                "tar_at_far_1e-4": val_centroid.get('tar_at_far_1e-4'),
            }
            for name in auc_names:
                value = val_auc.get(name)
                if value is not None and not math.isnan(float(value)):
                    val_metrics[f"auc_{name}"] = value
            if val_pose is not None:
                val_metrics.update(val_pose)

            process = ProgressMeter(
                train_metrics=train_metrics,
                test_metrics=val_metrics,
                prefix=f"Epoch {epoch + 1}:",
            )
            process.display()

            model_checkpoint(
                base_model, optimizer, epoch + 1,
                metrics=val_metrics, scheduler=scheduler,
            )
            current_best = val_metrics.get(best_metric_key)
            if current_best is not None:
                improved = (
                    current_best > best_metric_value
                    if best_metric_mode == 'max'
                    else current_best < best_metric_value
                )
                if improved:
                    best_metric_value = current_best
                    best_epoch = epoch + 1
                    torch.save(
                        {
                            "epoch": epoch + 1,
                            "model_state_dict": base_model.state_dict(),
                            "metrics": val_metrics,
                            "metric_key": best_metric_key,
                            "metric_value": current_best,
                        },
                        best_checkpoint_path,
                    )
                    print(
                        f"[best] epoch {epoch + 1}: {best_metric_key}={current_best:.4f} -> {best_checkpoint_path}"
                    )

            if early_stopping:
                es_metric_map = {
                    'cosine_auc': val_auc['id_cosine'],
                    'euclidean_auc': val_auc['id_euclidean'],
                    'centroid_margin': val_centroid['centroid_margin'],
                    'd_prime': val_centroid['d_prime'],
                    'fisher_ratio': val_centroid['fisher_ratio'],
                    'eer': val_centroid['eer'],
                    'verification_auc': val_centroid['verification_auc'],
                    'tar_at_far_1e-2': val_centroid.get('tar_at_far_1e-2'),
                    'tar_at_far_1e-3': val_centroid.get('tar_at_far_1e-3'),
                    'tar_at_far_1e-4': val_centroid.get('tar_at_far_1e-4'),
                    'auc_gender': val_auc.get('gender'),
                    'auc_spectacles': val_auc.get('spectacles'),
                    'auc_facial_hair': val_auc.get('facial_hair'),
                    'auc_pose': val_auc.get('pose'),
                    'auc_emotion': val_auc.get('emotion'),
                }
                if val_pose is not None:
                    es_metric_map.update(val_pose)
                es_values = [es_metric_map[k] for k in early_stopping.monitor_keys]
                early_stopping(es_values, base_model, epoch + 1)
                if early_stopping.early_stop:
                    early_stop = True

        if distributed:
            early_stop = bool(broadcast_object(early_stop, src=0))
        if early_stop:
            break
        scheduler.step(epoch)

    final_results = None
    if os.path.isfile(best_checkpoint_path):
        best_ckpt = torch.load(best_checkpoint_path, map_location="cpu", weights_only=False)
        base_model.load_state_dict(best_ckpt["model_state_dict"])
        if is_main:
            print(
                f"[best] Dùng checkpoint tốt nhất theo val: epoch={best_ckpt.get('epoch')} "
                f"{best_ckpt.get('metric_key')}={best_ckpt.get('metric_value')}"
            )
    elif is_main:
        print(f"[best] Không có checkpoint tốt nhất ({best_checkpoint_path}); dùng model hiện tại cho test.")

    test_data = gather_data(test_dataloader, base_model, device)
    final_centroid = compute_centroid_metrics(
        test_data,
        n_boot=int(open_set_kwargs.get('n_boot', 1000)),
        seed=int(open_set_kwargs.get('seed', 42)),
    )
    final_pose = compute_pose_metrics(test_data)
    if is_main:
        print("\n=== CENTROID (final, 95% bootstrap CI) ===")
        for key in ('centroid_margin', 'd_prime', 'fisher_ratio', 'eer', 'verification_auc'):
            ci = final_centroid.get(f'{key}_ci')
            print(f"  {key}: {final_centroid[key]}  CI={ci}")
            writer.add_scalar(f'CentroidFinal/{key}', final_centroid[key], global_step=conf['epochs'])
            if ci is not None:
                writer.add_scalar(f'CentroidFinal/{key}_lo', ci[0], global_step=conf['epochs'])
                writer.add_scalar(f'CentroidFinal/{key}_hi', ci[1], global_step=conf['epochs'])
        if final_pose is not None:
            print("\n=== POSE REGRESSION (final, 6DRepNet) ===")
            for key, value in final_pose.items():
                print(f"  {key}: {value}")
                if key != 'pose_n_samples' and not math.isnan(float(value)):
                    writer.add_scalar(f'PoseFinal/{key}', value, global_step=conf['epochs'])

    open_set_results = evaluate_open_set(
        base_model,
        device=device,
        test_dataloader=test_dataloader,
        **open_set_kwargs,
    )
    if is_main and open_set_results is not None:
        print("\n=== OPEN-SET (probe/gallery) ===")
        for key, metric_value in open_set_results.items():
            print(f"  {key}: {metric_value}")
            if key != 'cmc' and isinstance(metric_value, (int, float)):
                writer.add_scalar(f'OpenSet/{key}', metric_value, global_step=conf['epochs'])

    if is_main:
        final_results = {
            "centroid_final": final_centroid,
            "open_set": open_set_results,
        }
        if final_pose is not None:
            final_results["pose"] = final_pose

    if distributed:
        dist.barrier()
    writer.close()
    return final_results
