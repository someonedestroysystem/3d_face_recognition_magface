#!/usr/bin/env python3
"""Chạy thực nghiệm trên Kaggle bằng Kaggle CLI, tải output và upload lên Google Drive.

Cách dùng:
    python scripts/run_kaggle.py --config configs/photometric_db_new/single_albedo_iresnet18.yaml

Yêu cầu:
- Đã cấu hình kaggle CLI (~/.kaggle/kaggle.json hoặc KAGGLE_USERNAME/KAGGLE_KEY).
- Local có rclone đã cấu hình remote (gdrive_dir trong config, ví dụ gdrive:runs/...).
- Dataset ảnh mặc định sullvyan2002/photometric-db-new; override env KAGGLE_DATA_DATASET.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def run(cmd, **kwargs):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run(cmd, check=True, **kwargs)


def detect_username():
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    kj = Path.home() / ".kaggle" / "kaggle.json"
    return json.loads(kj.read_text())["username"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (ROOT / config_path).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    conf = cfg["CONFIGURATION"]
    mode = "concat" if ("checkpoint_1" in conf or "type_1" in conf) else "single"
    experiment = config_path.stem
    run_id = args.run_id or f"{experiment}_{time.strftime('%Y%m%d-%H%M%S')}"

    user = detect_username()
    data_ds = os.environ.get("KAGGLE_DATA_DATASET", "sullyvan2002/photometric-db-new")
    config_rel = str(config_path.relative_to(ROOT))
    run_base = cfg.get("run_dir", "runs")
    gdrive_dir = str(cfg.get("gdrive_dir", "gdrive:runs")).rstrip("/")
    slug = f"fr-{experiment}".lower().replace("_", "-")[:50]

    tmp = Path(tempfile.mkdtemp(prefix="kaggle_run_"))
    try:
        # 1. Đóng gói code thành Kaggle dataset fr-code
        zip_path = tmp / "fr_code.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for folder in ("going_modular", "configs"):
                for p in sorted((ROOT / folder).rglob("*")):
                    if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                        zf.write(p, p.relative_to(ROOT))
            zf.write(ROOT / "requirements.txt", "requirements.txt")

        code_ds = tmp / "code_dataset"
        code_ds.mkdir()
        shutil.copy2(zip_path, code_ds / "fr_code.zip")
        (code_ds / "dataset-metadata.json").write_text(
            json.dumps(
                {"title": "fr-code", "id": f"{user}/fr-code", "licenses": [{"name": "CC0-1.0"}]},
                indent=2,
            ),
            encoding="utf-8",
        )
        exists = subprocess.run(
            ["kaggle", "datasets", "files", f"{user}/fr-code"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode == 0
        if exists:
            run(["kaggle", "datasets", "version", "-p", str(code_ds), "-m", f"update {run_id}"])
        else:
            run(["kaggle", "datasets", "create", "-p", str(code_ds)])

        # 2. Tạo kernel
        kernel_dir = tmp / "kernel"
        kernel_dir.mkdir()
        entry = f"""import glob, os, subprocess, sys, zipfile
os.chdir('/kaggle/working')
z = glob.glob('/kaggle/input/**/fr_code.zip', recursive=True)[0]
with zipfile.ZipFile(z) as zf:
    zf.extractall('.')
subprocess.run([sys.executable, '-m', 'going_modular.runners.{mode}', '--config', '{config_rel}', '--run-id', '{run_id}', '--environment', 'kaggle'], check=True)
"""
        (kernel_dir / "kernel_entry.py").write_text(entry, encoding="utf-8")
        (kernel_dir / "kernel-metadata.json").write_text(
            json.dumps(
                {
                    "id": f"{user}/{slug}",
                    "title": slug,
                    "code_file": "kernel_entry.py",
                    "language": "python",
                    "kernel_type": "script",
                    "is_private": True,
                    "enable_gpu": True,
                    "enable_internet": True,
                    "dataset_sources": [f"{user}/fr-code", data_ds],
                    "competition_sources": [],
                    "kernel_sources": [],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        run(["kaggle", "kernels", "push", "-p", str(kernel_dir)])

        # 3. Chờ kernel xong
        for i in range(1, 181):
            res = subprocess.run(
                ["kaggle", "kernels", "status", f"{user}/{slug}"],
                capture_output=True,
                text=True,
            )
            out = (res.stdout + res.stderr).strip()
            print(f"[{i}] {out}", flush=True)
            low = out.lower()
            if "complete" in low:
                break
            if "error" in low:
                raise SystemExit("Kernel Kaggle lỗi")
            time.sleep(30)
        else:
            raise SystemExit("Hết thời gian chờ kernel Kaggle")

        # 4. Tải output, tìm run dir
        out_dir = tmp / "output"
        run(["kaggle", "kernels", "output", f"{user}/{slug}", "-p", str(out_dir)])
        run_infos = sorted(out_dir.rglob("run_info.json"))
        if not run_infos:
            raise SystemExit("Không tìm thấy run_info.json trong output Kaggle")
        remote_run_dir = run_infos[0].parent

        # 5. Upload lên Google Drive rồi giữ lại metadata nhỏ ở local
        if not shutil.which("rclone"):
            raise SystemExit("Không tìm thấy rclone local để upload Drive")
        run(["rclone", "copy", str(remote_run_dir), f"{gdrive_dir}/{run_id}"])

        local_run_dir = ROOT / run_base / run_id
        local_run_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(remote_run_dir / "run_info.json", local_run_dir / "run_info.json")
        print(f"[kaggle] Xong. Drive: {gdrive_dir}/{run_id}")
        print(f"[kaggle] Metadata local: {local_run_dir}/run_info.json")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
