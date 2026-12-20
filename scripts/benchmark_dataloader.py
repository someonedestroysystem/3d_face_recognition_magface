#!/usr/bin/env python3
"""Benchmark throughput DataLoader cho cấu hình dataset hiện tại.

Cách dùng:
    python scripts/benchmark_dataloader.py --config configs/photometric_db_new/single_albedo_iresnet18_local.yaml
    python scripts/benchmark_dataloader.py --config ... --workers-list 0,2,4,8 --samples 256
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import albumentations as A
import yaml

from going_modular.dataloader.multitask import (
    ConcatCustomPhotometricDatasetV2,
    CustomPhotometricDataset,
    build_dataloader,
)


def _make_transform(conf):
    image_size = int(conf.get("image_size", 112))
    if "type_1" in conf and "type_2" in conf:
        targets = {"image2": "image", "albedo": "image", "normalmap": "image", "depthmap": "image"}
    else:
        targets = {"albedo": "image", "normalmap": "image", "depthmap": "image"}
    return A.Compose([A.Resize(image_size, image_size)], additional_targets=targets)


def _make_dataset(conf, split, transform):
    pose_mode = conf.get("pose_mode", "classification")
    if "type_1" in conf and "type_2" in conf:
        return ConcatCustomPhotometricDatasetV2(
            conf["dataset_dir"], split,
            conf["type_1"], conf["type_2"], transform,
            pose_mode=pose_mode,
        )
    return CustomPhotometricDataset(
        conf["dataset_dir"], split, transform, conf["type"],
        pose_mode=pose_mode,
    )


def _bench_one(conf, dataset, workers, prefetch, persistent, pin, samples):
    cfg = dict(conf)
    cfg["num_workers"] = int(workers)
    cfg["prefetch_factor"] = int(prefetch)
    cfg["persistent_workers"] = bool(persistent)
    cfg["pin_memory"] = bool(pin)
    loader = build_dataloader(dataset, cfg, batch_size=int(conf.get("eval_batch_size", 64)), shuffle=False)
    seen = 0
    t0 = time.perf_counter()
    first_batch = None
    for batch in loader:
        if first_batch is None:
            first_batch = time.perf_counter() - t0
        seen += batch[0].size(0)
        if seen >= samples:
            break
    elapsed = time.perf_counter() - t0
    return seen, elapsed, first_batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--workers-list", default="0,2,4")
    parser.add_argument("--prefetch-list", default="4")
    parser.add_argument("--no-persistent", action="store_true")
    parser.add_argument("--no-pin", action="store_true")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (ROOT / cfg_path).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    conf = dict(cfg.get("CONFIGURATION", {}))
    if args.dataset_dir:
        conf["dataset_dir"] = args.dataset_dir
    ds = Path(conf["dataset_dir"]).expanduser()
    if not ds.is_absolute():
        ds = (ROOT / ds).resolve()
    conf["dataset_dir"] = str(ds)

    transform = _make_transform(conf)
    dataset = _make_dataset(conf, args.split, transform)
    print(f"dataset={conf['dataset_dir']} split={args.split} n={len(dataset)}")
    print(f"{'workers':>8} {'prefetch':>8} {'persistent':>10} {'pin':>5} {'samples':>8} {'sec':>8} {'samples/s':>10} {'first_batch_s':>13}")
    for w in [x.strip() for x in args.workers_list.split(",") if x.strip()]:
        for pf in [x.strip() for x in args.prefetch_list.split(",") if x.strip()]:
            seen, elapsed, first = _bench_one(
                conf, dataset, int(w), int(pf),
                not args.no_persistent, not args.no_pin, args.samples,
            )
            rate = seen / elapsed if elapsed > 0 else 0.0
            print(
                f"{int(w):>8} {int(pf):>8} {str(not args.no_persistent):>10} "
                f"{str(not args.no_pin):>5} {seen:>8} {elapsed:>8.3f} {rate:>10.1f} "
                f"{(first or 0):>13.3f}"
            )


if __name__ == "__main__":
    main()
