#!/usr/bin/env python3
"""Đóng gói code cần thiết để chạy trên Kaggle (going_modular + scripts + configs).

Kết quả: kaggle_upload/fr-code/fr_code.zip + dataset-metadata.json.
"""

import argparse
import json
import os
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def detect_username():
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists():
        try:
            return json.loads(kaggle_json.read_text())["username"]
        except Exception:
            pass
    return "YOUR_KAGGLE_USERNAME"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--username", default=None)
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "kaggle_upload" / "fr-code"))
    args = parser.parse_args()
    username = args.username or detect_username()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    zip_path = out_dir / "fr_code.zip"
    include = ["going_modular", "scripts", "configs"]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in include:
            base = PROJECT_ROOT / folder
            if not base.exists():
                continue
            for path in sorted(base.rglob("*")):
                if not path.is_file():
                    continue
                if "__pycache__" in path.parts or path.suffix == ".pyc":
                    continue
                zf.write(path, path.relative_to(PROJECT_ROOT))
        req = PROJECT_ROOT / "requirements.txt"
        if req.exists():
            zf.write(req, req.name)

    metadata = {
        "title": "fr-code",
        "id": f"{username}/fr-code",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (out_dir / "dataset-metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[bundle] {zip_path}")
    print(f"[bundle] id={metadata['id']}")


if __name__ == "__main__":
    main()
