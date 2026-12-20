#!/usr/bin/env python3
import argparse
import datetime
import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def now_iso():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def json_default(value):
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (set, tuple)):
        return list(value)
    return str(value)


def resolve_path(path, environment=None):
    p = Path(str(path)).expanduser()
    if p.is_absolute():
        return p
    local = (ROOT / p).resolve()
    if local.exists():
        return local
    if environment == "kaggle":
        inp = Path("/kaggle/input")
        if inp.exists():
            for csv in inp.rglob("train_set.csv"):
                if csv.parent.name == p.name:
                    return csv.parent
            for csv in inp.rglob("train_set.csv"):
                if (csv.parent / "test_set.csv").exists():
                    return csv.parent
    return local


def build_transforms(conf):
    import albumentations as A
    from going_modular.utils.transforms import GaussianNoise, RandomResizedCropRect

    image_size = int(conf.get("image_size", 112))
    additional_targets = {
        "image2": "image",
        "albedo": "image",
        "depthmap": "image",
        "normal": "image",
    }
    train_transform = A.Compose(
        [
            RandomResizedCropRect(image_size),
            GaussianNoise(p=0.2),
            A.HorizontalFlip(p=0.5),
        ],
        additional_targets=additional_targets,
    )
    test_transform = A.Compose(
        [A.Resize(image_size, image_size)],
        additional_targets=additional_targets,
    )
    return train_transform, test_transform


def prepare(args, mode):
    import pandas as pd

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (ROOT / config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not cfg or "CONFIGURATION" not in cfg:
        raise SystemExit("Config cần có khóa 'CONFIGURATION'")

    conf = dict(cfg["CONFIGURATION"])
    environment = args.environment or cfg.get("environment", "local")
    experiment = config_path.stem
    seed = int(conf.get("seed", cfg.get("seed", 42)))

    if args.dataset_dir:
        conf["dataset_dir"] = args.dataset_dir
    conf["dataset_dir"] = str(
        resolve_path(conf.get("dataset_dir", "Photometric_DB_New"), environment)
    )
    train_csv = Path(conf["dataset_dir"]) / "train_set.csv"
    if not train_csv.is_file():
        raise SystemExit(f"Không thấy {train_csv}")
    if conf.get("num_classes") is None:
        conf["num_classes"] = int(pd.read_csv(train_csv)["id"].astype(str).nunique())
    if mode == "concat":
        for key in ("checkpoint_1", "checkpoint_2"):
            if not conf.get(key):
                raise SystemExit(f"Thiếu {key} trong config concat")

    run_base = Path(args.run_dir or cfg.get("run_dir", "runs"))
    if not run_base.is_absolute():
        run_base = (ROOT / run_base).resolve()
    run_id = args.run_id or f"{experiment}_{datetime.datetime.now():%Y%m%d-%H%M%S}"
    run_dir = run_base / run_id
    resume = bool(
        getattr(args, "resume", False)
        or conf.get("resume", False)
        or cfg.get("resume", False)
    )
    resume_checkpoint = None
    if run_dir.exists() and any(run_dir.iterdir()):
        if not resume:
            raise SystemExit(f"Run directory đã tồn tại và không rỗng: {run_dir}")
        resume_checkpoint = run_dir / "last_model.pth"
        if not resume_checkpoint.is_file():
            raise SystemExit(f"Resume cần checkpoint: {resume_checkpoint}")
        resume_checkpoint = str(resume_checkpoint)
    elif resume:
        raise SystemExit(f"Resume nhưng không tìm thấy run directory có dữ liệu: {run_dir}")
    conf["experiment_dir"] = str(run_dir)

    prep = {
        "conf": conf,
        "cfg": cfg,
        "config_path": str(config_path),
        "environment": environment,
        "experiment": experiment,
        "seed": seed,
        "run_id": run_id,
        "run_dir": str(run_dir),
        "resume": resume,
        "resume_checkpoint": resume_checkpoint,
    }
    if mode == "concat":
        prep["checkpoint_1"] = str(resolve_path(conf["checkpoint_1"], environment))
        prep["checkpoint_2"] = str(resolve_path(conf["checkpoint_2"], environment))
    return prep


def plan_gpus(prep, mode):
    from going_modular.utils import gpu as gpu_utils

    try:
        plan = gpu_utils.plan_gpus(prep["conf"], prep["cfg"])
    except ValueError as exc:
        raise SystemExit(str(exc))
    if plan.get("cpu"):
        print(f"[{mode}] CUDA không khả dụng, chạy CPU")
    elif plan["strategy"] == "ddp" and len(plan["gpus"]) <= 1:
        print(f"[{mode}] strategy=ddp nhưng chỉ phát hiện <= 1 GPU, dùng single path")
    return plan


def _ddp_worker(rank, prep, batch_sizes, world_size, train_fn):
    from going_modular.utils import gpu as gpu_utils

    gpu_utils.setup_distributed(rank=rank, world_size=world_size, local_rank=rank)
    try:
        train_fn(
            prep,
            rank=rank,
            world_size=world_size,
            local_rank=rank,
            local_batch_sizes=batch_sizes,
        )
    finally:
        gpu_utils.cleanup_distributed()


def resolve_pose_config(conf):
    mode = str(conf.get("pose_mode", "classification")).lower()
    if mode not in ("classification", "regression"):
        raise SystemExit(
            f"pose_mode phải là 'classification' hoặc 'regression', nhận được: {mode}"
        )
    if mode == "regression":
        return {
            "pose_mode": mode,
            "pose_out_dim": 3,
            "pose_scale": float(conf.get("pose_scale", 90.0)),
        }
    return {"pose_mode": mode, "pose_out_dim": 2, "pose_scale": 1.0}


def setup_training(
    conf,
    cfg,
    seed,
    rank,
    world_size,
    local_rank,
    local_batch_sizes,
    create_dataloaders,
    mode,
    sync_bn_auto=True,
):
    import torch

    from going_modular.dataloader.multitask import (
        DistributedUniqueIdBatchSampler,
        build_dataloader,
        get_train_labels,
    )
    from going_modular.utils import gpu as gpu_utils

    distributed = world_size > 1
    if distributed and not gpu_utils.is_distributed():
        gpu_utils.setup_distributed(rank=rank, world_size=world_size, local_rank=local_rank)

    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    conf["device"] = device
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = bool(conf.get("cudnn_benchmark", True))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_transform, test_transform = build_transforms(conf)
    train_dataloader, val_dataloader, test_dataloader = create_dataloaders(
        conf, train_transform, test_transform
    )
    train_eval_dataloader = train_dataloader

    gpu_cfg = conf.get("gpu") or cfg.get("gpu") or {}
    raw_sync_bn = conf.get("sync_bn", gpu_cfg.get("sync_bn", None))
    if isinstance(raw_sync_bn, str):
        low = raw_sync_bn.lower()
        if low == "auto":
            raw_sync_bn = None
        elif low in ("true", "1", "yes"):
            raw_sync_bn = True
        elif low in ("false", "0", "no"):
            raw_sync_bn = False

    if distributed:
        batch_sizes = [int(x) for x in local_batch_sizes]
        if raw_sync_bn is None:
            sync_bn = (min(batch_sizes) < 32) if sync_bn_auto else False
        else:
            sync_bn = bool(raw_sync_bn)
        train_data = train_dataloader.dataset
        local_bs = batch_sizes[rank]
        if conf.get("use_sampler", False):
            labels = get_train_labels(train_data)
            batch_sampler = DistributedUniqueIdBatchSampler(
                labels,
                local_batch_sizes=batch_sizes,
                rank=rank,
                seed=seed,
                drop_last=bool(conf.get("ddp_drop_last", False)),
            )
            train_dataloader = build_dataloader(
                train_data,
                conf,
                batch_sampler=batch_sampler,
                training=True,
                rank=rank,
            )
            steps = len(batch_sampler)
        else:
            sampler = gpu_utils.SMWeightedDistributedSampler(
                train_data,
                global_batch_size=int(conf["batch_size"]),
                local_batch_sizes=batch_sizes,
                rank=rank,
                shuffle=True,
                seed=seed,
                drop_last=bool(conf.get("ddp_drop_last", False)),
            )
            train_dataloader = build_dataloader(
                train_data,
                conf,
                batch_size=local_bs,
                sampler=sampler,
                training=True,
                rank=rank,
            )
            steps = len(sampler) // max(1, local_bs)
        train_eval_dataloader = gpu_utils.shard_eval_dataloader(
            build_dataloader(
                train_data,
                conf,
                batch_size=int(conf.get("eval_batch_size", 64)),
                shuffle=False,
                rank=rank,
            ),
            rank,
            world_size,
        )
        val_dataloader = gpu_utils.shard_eval_dataloader(val_dataloader, rank, world_size)
        test_dataloader = gpu_utils.shard_eval_dataloader(test_dataloader, rank, world_size)
        conf["ddp_loss_scale"] = gpu_utils.loss_scale_for_rank(batch_sizes, rank)
        conf["local_batch_size"] = local_bs
        conf["world_size"] = world_size
        print(
            f"[{mode}][rank {rank}/{world_size}] device={torch.cuda.get_device_name(local_rank)} "
            f"local_batch={local_bs} loss_scale={conf['ddp_loss_scale']:.4f} "
            f"steps={steps} sync_bn={sync_bn}"
        )
    else:
        sync_bn = False
        conf["ddp_loss_scale"] = 1.0
        if torch.cuda.is_available():
            print(f"[{mode}] GPU: {torch.cuda.get_device_name(0)}")
        else:
            print(f"[{mode}] CPU")

    return {
        "device": device,
        "train_dataloader": train_dataloader,
        "val_dataloader": val_dataloader,
        "test_dataloader": test_dataloader,
        "train_eval_dataloader": train_eval_dataloader,
        "sync_bn": sync_bn,
    }


def build_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--run-dir", default=None, help="Override run_dir trong config")
    parser.add_argument("--dataset-dir", default=None, help="Override dataset_dir")
    parser.add_argument("--environment", default=None, choices=["local", "server", "kaggle"])
    parser.add_argument("--resume", action="store_true", help="Resume từ last_model.pth trong run dir")
    return parser


def run_main(mode, args, train_fn):
    prep = prepare(args, mode)
    run_dir = Path(prep["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)

    plan = plan_gpus(prep, mode)
    strategy = plan["strategy"]
    infos = plan["gpus"]
    weights = plan["weights"]
    batch_sizes = plan["batch_sizes"]
    started_at = now_iso()
    if prep.get("resume") and (run_dir / "run_info.json").is_file():
        try:
            old_info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
            started_at = old_info.get("started_at") or started_at
        except Exception:
            pass
    info = {
        "run_id": prep["run_id"],
        "experiment": prep["experiment"],
        "environment": prep["environment"],
        "config": prep["config_path"],
        "dataset_dir": prep["conf"]["dataset_dir"],
        "run_dir": str(run_dir),
        "gdrive_dir": prep["cfg"].get("gdrive_dir"),
        "started_at": started_at,
        "finished_at": None,
        "resumed": bool(prep.get("resume")),
    }
    if infos:
        info["gpu_plan"] = {
            "strategy": strategy,
            "gpus": [g.to_dict() for g in infos],
            "weights": weights,
            "local_batch_sizes": batch_sizes,
            "weight_by": plan.get("weight_by"),
        }
        for idx, g in enumerate(infos):
            extra = f" local_batch={batch_sizes[idx]}" if batch_sizes else ""
            print(
                f"[{mode}] gpu {g.index}: {g.name} | SM={g.sm_count} | "
                f"mem={g.total_memory_gb:.1f}GB free={g.free_memory_gb}GB | "
                f"clock={g.clock_rate_mhz}MHz | {g.capability}{extra}"
            )
        print(f"[{mode}] weight_by={plan.get('weight_by')} weights={weights}")
    (run_dir / "run_info.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if strategy == "ddp":
        import torch
        from going_modular.utils import gpu as gpu_utils

        old_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g.index) for g in infos)
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(gpu_utils.find_free_port())
        print(f"[{mode}] DDP world_size={len(infos)} local_batch_sizes={batch_sizes}")
        try:
            torch.multiprocessing.spawn(
                _ddp_worker,
                nprocs=len(infos),
                args=(prep, batch_sizes, len(infos), train_fn),
                join=True,
            )
        finally:
            if old_visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old_visible
    else:
        train_fn(prep, rank=0, world_size=1, local_rank=0, local_batch_sizes=None)

    info["finished_at"] = now_iso()
    (run_dir / "run_info.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[{mode}] done: {run_dir}")
