#!/usr/bin/env python3
"""Chuẩn bị thư mục upload Kaggle cho checkpoint và code.

Chạy từ thư mục gốc project:
    python preprocess/prepare_kaggle_upload.py
    python preprocess/prepare_kaggle_upload.py --username your_kaggle_username

Kết quả:
    kaggle_upload/face-ckpt-iresnet18/
        albedo_iresnet18_last_model.pth
        normalmap_iresnet18_last_model.pth
        dataset-metadata.json
    kaggle_upload/fr-code/
        fr_code.zip
        dataset-metadata.json
"""

import argparse
import json
import os
import shutil
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = PROJECT_ROOT / "kaggle_upload"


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


def write_metadata(folder: Path, title: str, username: str):
    metadata = {
        "title": title,
        "id": f"{username}/{title}",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (folder / "dataset-metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False)
    )


def zip_code(out_zip: Path):
    req = PROJECT_ROOT / "requirements.txt"
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted((PROJECT_ROOT / "going_modular").rglob("*")):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            zf.write(path, path.relative_to(PROJECT_ROOT))
        if req.exists():
            zf.write(req, req.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--username", default=None, help="Kaggle username")
    args = parser.parse_args()
    username = args.username or detect_username()

    ckpt_out = OUT_ROOT / "face-ckpt-iresnet18"
    ckpt_out.mkdir(parents=True, exist_ok=True)

    mappings = {
        PROJECT_ROOT / "experiments/Single_ALBEDO_Iresnet18/last_model.pth":
            "albedo_iresnet18_last_model.pth",
        PROJECT_ROOT / "experiments/Single_NORMALMAP_Iresnet18/last_model.pth":
            "normalmap_iresnet18_last_model.pth",
    }

    for src, name in mappings.items():
        if not src.exists():
            raise SystemExit(f"Không thấy checkpoint: {src}")
        dst = ckpt_out / name
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            print(f"Đã có: {dst}")
        else:
            print(f"Copy {src} -> {dst}")
            shutil.copy2(src, dst)

    write_metadata(ckpt_out, "face-ckpt-iresnet18", username)

    code_out = OUT_ROOT / "fr-code"
    code_out.mkdir(parents=True, exist_ok=True)
    zip_path = code_out / "fr_code.zip"
    print(f"Zip code -> {zip_path}")
    zip_code(zip_path)
    write_metadata(code_out, "fr-code", username)

    print("\n=== Xong ===")
    print(f"Checkpoint folder : {ckpt_out}")
    print(f"Code zip folder   : {code_out}")
    print("\nUpload bằng UI:")
    print("  - Dataset 1: face-ckpt-iresnet18 (upload 2 file .pth + metadata, hoặc cả folder)")
    print("  - Dataset 2: fr-code (upload fr_code.zip)")
    print("  - Dataset 3: Photometric_DB_New (upload folder hoặc zip)")
    print("\nUpload bằng Kaggle CLI (nếu đã cài):")
    print(f"  kaggle datasets create -p {ckpt_out}")
    print(f"  kaggle datasets create -p {code_out}")
    print("  # Dataset ảnh: zip Photometric_DB_New rồi tạo dataset tương tự")
    print("\nLưu ý: sửa 'id' trong dataset-metadata.json nếu username chưa đúng.")


if __name__ == "__main__":
    main()
