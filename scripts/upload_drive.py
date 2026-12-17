#!/usr/bin/env python3
"""Nén 1 thư mục run và upload lên Google Drive bằng rclone.

Yêu cầu: `rclone` đã cài và cấu hình remote (ví dụ remote tên `gdrive`).
Cách cấu hình rclone (một lần): `rclone config` -> new remote -> drive -> OAuth/service account.

Ví dụ:
    python scripts/upload_drive.py --run-dir runs/photometric_db_new/<run_id> \
        --remote gdrive --remote-base runs

Script cập nhật run.json (storage=google_drive, drive_path, uploaded=true) và manifest.
"""

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _now_iso():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--remote", default=os.environ.get("DRIVE_REMOTE", "gdrive"))
    parser.add_argument("--remote-base", default=os.environ.get("DRIVE_BASE", "runs"))
    parser.add_argument("--keep-archive", action="store_true")
    parser.add_argument("--delete-run-dir", action="store_true")
    parser.add_argument("--runs-root", default=str(PROJECT_ROOT / "runs"))
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "runs_manifest.csv"))
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    meta_path = run_dir / "run.json"
    if not meta_path.is_file():
        raise SystemExit(f"Không tìm thấy {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    dataset = meta.get("dataset") or run_dir.parent.name
    run_id = meta.get("run_id") or run_dir.name

    rclone = shutil.which("rclone")
    if not rclone:
        raise SystemExit("Không tìm thấy rclone trong PATH. Cài rclone và cấu hình remote trước.")

    archive = run_dir.parent / f"{run_id}.tar.gz"
    if archive.exists():
        archive.unlink()
    print(f"[upload] nén {run_dir} -> {archive}")
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(run_dir, arcname=run_id)

    dest = f"{args.remote}:{args.remote_base}/{dataset}/{run_id}.tar.gz"
    print(f"[upload] {archive} -> {dest}")
    res = subprocess.run([rclone, "copyto", str(archive), dest], check=False)
    if res.returncode != 0:
        raise SystemExit(
            f"Upload thất bại (rclone exit={res.returncode}). "
            f"Giữ nguyên {run_dir} để retry; archive: {archive}"
        )

    now = _now_iso()
    storage = meta.setdefault("storage", {})
    storage["type"] = "google_drive"
    storage["drive_path"] = f"{args.remote_base}/{dataset}/{run_id}.tar.gz"
    storage["uploaded"] = True
    storage["uploaded_at"] = now
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    sidecar_dest = f"{args.remote}:{args.remote_base}/{dataset}/{run_id}.run.json"
    subprocess.run([rclone, "copyto", str(meta_path), sidecar_dest], check=False)

    try:
        from scripts.runs import sync_manifest

        sync_manifest(runs_root=args.runs_root, manifest_path=args.manifest)
    except Exception as exc:
        print(f"[warn] Không cập nhật manifest: {exc}", file=sys.stderr)

    print(f"[upload] Xong: {dest}")

    if not args.keep_archive:
        try:
            archive.unlink()
        except OSError:
            pass

    if args.delete_run_dir:
        shutil.rmtree(run_dir)
        print(f"[upload] Đã xóa thư mục local: {run_dir}")


if __name__ == "__main__":
    main()
