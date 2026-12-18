#!/usr/bin/env python3
"""Runner cho thực nghiệm concat 2 modality (thay cho notebook).

Cách dùng:
    python -m going_modular.runners.concat --config configs/photometric_db_new/concat_albedo_normal_iresnet18.yaml
"""

import argparse
import datetime
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def now_iso():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _json_default(value):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--run-dir", default=None, help="Override run_dir trong config")
    parser.add_argument("--dataset-dir", default=None, help="Override dataset_dir")
    parser.add_argument("--environment", default=None, choices=["local", "server", "kaggle"])
    args = parser.parse_args()

    import albumentations as A
    import pandas as pd
    import torch
    from torch.optim import Adam
    from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

    from going_modular.dataloader.multitask import (
        create_concatv2_multitask_dataloader,
        create_probe_gallery_dataloaders,
        create_val_dataloader,
    )
    from going_modular.loss.ConcatMultiTaskLoss import ConcatMultiTaskLoss
    from going_modular.model.ConcatMTLFaceRecognition import ConcatMTLFaceRecognitionV2
    from going_modular.model.MTLFaceRecognition import MTLFaceRecognition
    from going_modular.train_eval.concat_train import fit
    from going_modular.utils.ModelCheckPoint import ModelCheckpoint
    from going_modular.utils.MultiMetricEarlyStopping import MultiMetricEarlyStopping
    from going_modular.utils.transforms import GaussianNoise, RandomResizedCropRect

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
    conf["dataset_dir"] = str(resolve_path(conf.get("dataset_dir", "Photometric_DB_New"), environment))
    train_csv = Path(conf["dataset_dir"]) / "train_set.csv"
    if not train_csv.is_file():
        raise SystemExit(f"Không thấy {train_csv}")
    if conf.get("num_classes") is None:
        conf["num_classes"] = int(pd.read_csv(train_csv)["id"].astype(str).nunique())

    run_base = Path(args.run_dir or cfg.get("run_dir", "runs"))
    if not run_base.is_absolute():
        run_base = (ROOT / run_base).resolve()
    run_id = args.run_id or f"{experiment}_{datetime.datetime.now():%Y%m%d-%H%M%S}"
    run_dir = run_base / run_id
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f"Run directory đã tồn tại và không rỗng: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    conf["experiment_dir"] = str(run_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        print(f"[concat] GPU: {torch.cuda.get_device_name(0)}")
    conf["device"] = device
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    image_size = int(conf.get("image_size", 112))
    train_transform = A.Compose(
        [
            RandomResizedCropRect(image_size),
            GaussianNoise(p=0.2),
            A.HorizontalFlip(p=0.5),
        ],
        additional_targets={
            "image2": "image",
            "albedo": "image",
            "depthmap": "image",
            "normal": "image",
        },
    )
    test_transform = A.Compose(
        [A.Resize(image_size, image_size)],
        additional_targets={
            "image2": "image",
            "albedo": "image",
            "depthmap": "image",
            "normal": "image",
        },
    )

    train_dataloader, test_dataloader = create_concatv2_multitask_dataloader(
        conf, train_transform, test_transform
    )
    val_dataloader = create_val_dataloader(conf, test_transform, concat=True)
    probe_dataloader, gallery_dataloader = create_probe_gallery_dataloaders(
        conf, test_transform, concat=True
    )

    ckpt1 = resolve_path(conf["checkpoint_1"], environment)
    ckpt2 = resolve_path(conf["checkpoint_2"], environment)
    state1 = torch.load(ckpt1, map_location="cpu", weights_only=True)["model_state_dict"]
    state2 = torch.load(ckpt2, map_location="cpu", weights_only=True)["model_state_dict"]

    backbone1 = MTLFaceRecognition(conf["backbone"], conf["num_classes"])
    backbone2 = MTLFaceRecognition(conf["backbone"], conf["num_classes"])
    backbone1.load_state_dict(
        {k.replace("module.", ""): v for k, v in state1.items()}, strict=False
    )
    backbone2.load_state_dict(
        {k.replace("module.", ""): v for k, v in state2.items()}, strict=False
    )

    model = ConcatMTLFaceRecognitionV2(backbone1, backbone2, conf["num_classes"])
    for p in model.mtl_backbone1.parameters():
        p.requires_grad = False
    for p in model.mtl_backbone2.parameters():
        p.requires_grad = False

    criterion = ConcatMultiTaskLoss(str(train_csv), conf)
    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=float(conf["base_lr"])
    )
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=40, T_mult=1, eta_min=1e-6)
    model_checkpoint = ModelCheckpoint(
        output_dir=str(run_dir),
        save_freq=int(conf.get("save_freq", 5)),
        verbose=1,
    )
    early_stopping = MultiMetricEarlyStopping(
        monitor_keys=["cosine_auc"],
        patience=1500,
        mode="max",
        verbose=0,
        save_dir=str(run_dir),
        start_from_epoch=0,
    )

    info = {
        "run_id": run_id,
        "experiment": experiment,
        "environment": environment,
        "config": str(config_path),
        "dataset_dir": conf["dataset_dir"],
        "run_dir": str(run_dir),
        "gdrive_dir": cfg.get("gdrive_dir"),
        "started_at": now_iso(),
        "finished_at": None,
    }
    (run_dir / "run_info.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[concat] env={environment} run_dir={run_dir} device={device}")

    final_results = fit(
        conf=conf,
        start_epoch=0,
        model=model,
        train_dataloader=train_dataloader,
        test_dataloader=test_dataloader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        early_stopping=early_stopping,
        model_checkpoint=model_checkpoint,
        probe_dataloader=probe_dataloader,
        gallery_dataloader=gallery_dataloader,
        open_set_kwargs={"n_boot": 1000, "seed": seed},
        val_dataloader=val_dataloader,
    )
    if final_results is not None:
        (run_dir / "final_metrics.json").write_text(
            json.dumps(final_results, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )

    info["finished_at"] = now_iso()
    (run_dir / "run_info.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[concat] done: {run_dir}")


if __name__ == "__main__":
    main()
