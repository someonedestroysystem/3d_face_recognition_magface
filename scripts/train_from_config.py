#!/usr/bin/env python3
"""Chạy 1 thực nghiệm từ file YAML mà không sửa logic going_modular.

Ví dụ:
    python scripts/train_from_config.py --config configs/photometric_db_new/single_albedo_iresnet18.yaml

Output nằm trong runs/<dataset>/<run_id>/ (logs, checkpoints, config snapshot, run.json).
"""

import argparse
import datetime
import hashlib
import importlib
import json
import os
import random
import socket
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _now_iso():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _git_commit():
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PROJECT_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _load_loader(path):
    module_name, func_name = path.split(":", 1)
    module = importlib.import_module(module_name)
    return getattr(module, func_name)


def _resolve_dataset_dir(dataset_dir):
    p = Path(str(dataset_dir)).expanduser()
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    return (PROJECT_ROOT / p).resolve()


def _json_default(value):
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (set, tuple)):
        return list(value)
    return str(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Đường dẫn file YAML cấu hình")
    parser.add_argument("--run-id", default=None, help="Run id (mặc định tự sinh)")
    parser.add_argument("--runs-root", default=str(PROJECT_ROOT / "runs"))
    parser.add_argument("--dataset-dir", default=None, help="Override dataset_dir trong config")
    parser.add_argument("--origin-kind", default="local", choices=["local", "vm", "kaggle", "github_actions"])
    parser.add_argument("--origin-detail", default=None, help="Host / Kaggle account / workflow id")
    parser.add_argument("--origin-ref", default="", help="Đường dẫn remote / kernel slug / workflow URL")
    parser.add_argument("--device", default=None, help="cuda / cpu (mặc định tự chọn)")
    args = parser.parse_args()

    import yaml

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (PROJECT_ROOT / config_path).resolve()
    if not config_path.is_file():
        raise SystemExit(f"Không tìm thấy config: {config_path}")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    dataset = str(config.get("dataset") or config.get("dataset_name") or "").strip()
    if not dataset:
        raise SystemExit("Config thiếu trường 'dataset'")
    experiment = str(config.get("experiment") or config_path.stem)

    seed = int(config.get("seed", 42))
    run_id = args.run_id or f"{experiment}_{datetime.datetime.now():%Y%m%d-%H%M%S}"
    runs_root = Path(args.runs_root)
    if not runs_root.is_absolute():
        runs_root = (PROJECT_ROOT / runs_root).resolve()
    run_dir = runs_root / dataset / run_id
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f"Run directory đã tồn tại và không rỗng: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import torch
    import pandas as pd
    from torch.optim import Adam
    from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

    from going_modular.model.MTLFaceRecognition import MTLFaceRecognition
    from going_modular.loss.MultiTaskLoss import MultiTaskLoss
    from going_modular.train_eval.train import fit
    from going_modular.utils.MultiMetricEarlyStopping import MultiMetricEarlyStopping
    from going_modular.utils.ModelCheckPoint import ModelCheckpoint

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    conf = dict(config)
    conf.pop("dataset", None)
    conf.pop("dataset_loader", None)
    conf.setdefault("type", conf.pop("data_type", "albedo"))
    if args.dataset_dir:
        conf["dataset_dir"] = args.dataset_dir
    dataset_dir = _resolve_dataset_dir(conf.get("dataset_dir", dataset))
    conf["dataset_dir"] = str(dataset_dir)
    conf["experiment_dir"] = str(run_dir)
    conf["device"] = device
    conf["seed"] = seed
    conf.setdefault("num_workers", 4)
    conf.setdefault("batch_size", 64)
    conf.setdefault("image_size", 112)

    train_csv = dataset_dir / "train_set.csv"
    if conf.get("num_classes") is None:
        if not train_csv.is_file():
            raise SystemExit(f"Không tìm thấy {train_csv} để tính num_classes")
        conf["num_classes"] = int(pd.read_csv(train_csv)["id"].astype(str).nunique())

    loader_path = config.get("dataset_loader") or "scripts.loaders.photometric_db_new:create_dataloaders"
    try:
        loader_fn = _load_loader(loader_path)
    except Exception as exc:
        raise SystemExit(f"Không load được dataset_loader '{loader_path}': {exc}")

    loaders = loader_fn(conf)
    if not isinstance(loaders, dict):
        raise SystemExit("dataset_loader phải trả về dict {'train','test','probe','gallery'}")
    train_dataloader = loaders["train"]
    test_dataloader = loaders["test"]
    probe_dataloader = loaders.get("probe")
    gallery_dataloader = loaders.get("gallery")

    model = MTLFaceRecognition(conf["backbone"], conf["num_classes"])
    criterion = MultiTaskLoss(str(train_csv), conf)
    optimizer = Adam(model.parameters(), lr=float(conf.get("base_lr", 1e-4)))
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=int(conf.get("scheduler_t0", 20)),
        T_mult=int(conf.get("scheduler_t_mult", 2)),
    )

    es_cfg = conf.get("early_stopping") or {}
    early_stopping = None
    if es_cfg.get("enabled", False) or es_cfg.get("monitor_keys"):
        early_stopping = MultiMetricEarlyStopping(
            monitor_keys=es_cfg.get("monitor_keys", ["centroid_margin", "d_prime", "fisher_ratio"]),
            patience=int(es_cfg.get("patience", 30)),
            mode=es_cfg.get("mode", "max"),
            verbose=int(es_cfg.get("verbose", 1)),
            save_dir=str(run_dir),
            start_from_epoch=int(es_cfg.get("start_from_epoch", 0)),
        )

    model_checkpoint = ModelCheckpoint(
        output_dir=str(run_dir),
        save_freq=int(conf.get("save_freq", 5)),
        verbose=1,
    )

    open_set_kwargs = dict(conf.get("open_set") or {"n_boot": 1000, "seed": seed})
    conf_snapshot = dict(config)
    conf_snapshot["_resolved"] = {
        "run_id": run_id,
        "dataset": dataset,
        "experiment": experiment,
        "dataset_dir": str(dataset_dir),
        "device": device,
        "num_classes": conf["num_classes"],
        "seed": seed,
    }
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(conf_snapshot, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    print(f"[run] id={run_id} dataset={dataset} experiment={experiment}")
    print(f"[run] dir={run_dir} device={device} num_classes={conf['num_classes']}")

    open_set_results = fit(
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
        open_set_kwargs=open_set_kwargs,
    )

    if open_set_results is not None:
        (run_dir / "open_set_results.json").write_text(
            json.dumps(open_set_results, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )

    now = _now_iso()
    is_local = args.origin_kind == "local"
    origin_detail = args.origin_detail or (socket.gethostname() if is_local else "")
    run_meta = {
        "run_id": run_id,
        "dataset": dataset,
        "experiment": experiment,
        "git_commit": _git_commit(),
        "config": str(config_path),
        "config_hash": hashlib.sha1(config_path.read_bytes()).hexdigest()[:12],
        "seed": seed,
        "origin": {
            "kind": args.origin_kind,
            "detail": origin_detail,
            "ref": args.origin_ref,
        },
        "storage": {
            "type": "local",
            "drive_path": None,
            "drive_link": None,
            "uploaded": False,
            "uploaded_at": None,
        },
        "artifacts": {
            "downloaded": is_local,
            "downloaded_at": now if is_local else None,
            "local_path": str(run_dir) if is_local else None,
        },
    }
    (run_dir / "run.json").write_text(
        json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    try:
        subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "runs.py"), "sync", "--runs-root", str(runs_root)],
            check=False,
        )
    except Exception:
        pass

    print(f"[done] run metadata: {run_dir / 'run.json'}")


if __name__ == "__main__":
    main()
