#!/usr/bin/env python3
"""Template kernel entry cho Kaggle CI (workflow thay các placeholder __...__)."""

import glob
import os
import subprocess
import sys
import zipfile

WORKDIR = "/kaggle/working"
CONFIG = "__CONFIG__"
DATASET_DIR = "__DATASET_DIR__"
RUN_ID = "__RUN_ID__"
ORIGIN_DETAIL = "__ORIGIN_DETAIL__"
ORIGIN_REF = "__ORIGIN_REF__"

os.makedirs(WORKDIR, exist_ok=True)
os.chdir(WORKDIR)

zip_paths = glob.glob("/kaggle/input/**/fr_code.zip", recursive=True)
if not zip_paths:
    raise SystemExit("Không tìm thấy fr_code.zip trong /kaggle/input")
with zipfile.ZipFile(zip_paths[0]) as zf:
    zf.extractall(WORKDIR)

for module_name, package in (("yaml", "pyyaml"), ("OpenEXR", "openexr")):
    try:
        __import__(module_name)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", package], check=True)

cmd = [
    sys.executable,
    "scripts/train_from_config.py",
    "--config",
    CONFIG,
    "--dataset-dir",
    DATASET_DIR,
    "--run-id",
    RUN_ID,
    "--runs-root",
    os.path.join(WORKDIR, "runs"),
    "--origin-kind",
    "kaggle",
    "--origin-detail",
    ORIGIN_DETAIL,
    "--origin-ref",
    ORIGIN_REF,
]
print("Running:", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)
