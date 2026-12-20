#!/usr/bin/env python3
"""Kiểm tra trạng thái các run trong runs_summary.csv trên server/Kaggle.

- Nếu run đã finish và có file trên Google Drive: tự tải và giải nén vào thư mục
  `run_dir` (lấy từ config của run), sau đó đánh dấu downloaded=yes.
- Có thể chỉ kiểm tra trạng thái với --status-only.

Cách dùng:
    python scripts/check_runs.py
    python scripts/check_runs.py --status-only
    python scripts/check_runs.py --run-id <run_id>
    python scripts/check_runs.py --environment kaggle
"""

import argparse
import csv
import json
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "runs_summary.csv"
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


def read_rows():
    if not SUMMARY.exists():
        return []
    with SUMMARY.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def update_summary(run_id, environment, status=None, downloaded=None):
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "record_run.py"),
        "--run-id", run_id,
        "--environment", environment,
    ]
    if status is not None:
        cmd += ["--status", status]
    if downloaded is not None:
        cmd += ["--downloaded", downloaded]
    subprocess.run(cmd, check=False)


def get_run_paths(row):
    cfg_path = Path(row.get("config", ""))
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    run_base = ROOT / "runs"
    if cfg_path.is_file():
        try:
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            rb = Path(cfg.get("run_dir", "runs"))
            run_base = rb if rb.is_absolute() else (ROOT / rb)
        except Exception:
            pass
    drive_location = (row.get("drive_location") or "").strip()
    return cfg_path, run_base, drive_location


def drive_file_exists(drive_path):
    drive_path = drive_path.strip()
    if not drive_path or ":" not in drive_path:
        return False, "drive_location không hợp lệ"
    if "/" in drive_path:
        parent, fname = drive_path.rsplit("/", 1)
    else:
        parent, fname = drive_path, ""
    try:
        res = subprocess.run(
            ["rclone", "lsf", "--files-only", parent],
            capture_output=True,
            text=True,
            timeout=90,
        )
    except Exception as exc:
        return False, str(exc)
    if res.returncode != 0:
        return False, (res.stderr or res.stdout).strip()
    names = {line.strip() for line in res.stdout.splitlines() if line.strip()}
    return fname in names, None


def delete_drive_file(drive_path):
    drive_path = drive_path.strip()
    if not drive_path or ":" not in drive_path:
        return False, "drive_location không hợp lệ"
    try:
        res = subprocess.run(
            ["rclone", "deletefile", "--drive-use-trash=false", drive_path],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except Exception as exc:
        return False, str(exc)
    if res.returncode != 0:
        return False, (res.stderr or res.stdout or "").strip()
    return True, None


def download_and_extract(drive_path, run_base, run_id):
    run_base.mkdir(parents=True, exist_ok=True)
    archive = run_base / f"{run_id}.tar.gz"
    print(f"  -> Tải {drive_path} ...", flush=True)
    res = subprocess.run(
        ["rclone", "copyto", drive_path, str(archive)],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError((res.stderr or res.stdout or "").strip() or "rclone copyto failed")
    target = run_base / run_id
    if target.exists() and any(target.iterdir()):
        print(f"  [warn] Thư mục {target} đã có dữ liệu, giải nén ghi đè", flush=True)
    print(f"  -> Giải nén vào {run_base}", flush=True)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(run_base)
    try:
        archive.unlink()
    except OSError:
        pass
    deleted, derr = delete_drive_file(drive_path)
    if deleted:
        print(f"  -> Đã xóa vĩnh viễn file trên Drive: {drive_path}", flush=True)
    else:
        print(f"  [warn] Không xóa được file trên Drive: {derr}", flush=True)
    return target


def ssh_process_running(row):
    host = (row.get("account_or_host") or "").split(" (")[0].strip()
    run_id = row["run_id"]
    if not host:
        return None
    remote_cmd = f"ps -eo args | grep -F {shlex.quote(run_id)} | grep -v grep | head -1"
    try:
        res = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, remote_cmd],
            capture_output=True,
            text=True,
            timeout=25,
        )
    except Exception as exc:
        return None
    if res.returncode != 0:
        return None
    return bool(res.stdout.strip())


def build_kaggle_env_by_username():
    import run_kaggle

    run_kaggle.load_env(run_kaggle.ENV_FILE)
    accounts = run_kaggle.load_accounts()
    tmp_dir = Path(tempfile.mkdtemp(prefix="check_kaggle_"))
    mapping = {}
    for acc in accounts:
        env, cfg_dir = run_kaggle.make_kaggle_env(tmp_dir, acc)
        try:
            username = run_kaggle.resolve_username(acc, env, cfg_dir)
            mapping[username] = env
        except Exception:
            continue
    return mapping, tmp_dir


def kaggle_kernel_status(kaggle_env, username, slug):
    try:
        res = subprocess.run(
            ["kaggle", "kernels", "status", f"{username}/{slug}"],
            capture_output=True,
            text=True,
            env=kaggle_env,
            timeout=60,
        )
    except Exception as exc:
        return "unknown", str(exc)
    out = (res.stdout + res.stderr).strip()
    low = out.lower()
    if "not found" in low or "404" in low:
        return "not_found", out
    if "complete" in low:
        return "complete", out
    if "error" in low or "failed" in low:
        return "error", out
    if "cancel" in low:
        return "cancelled", out
    if any(k in low for k in ("running", "queued", "pending", "starting", "initializing")):
        return "running", out
    return "unknown", out


def check_row(row, status_only=False, kaggle_cache=None):
    run_id = row["run_id"]
    env_kind = row.get("environment", "")
    drive_location = (row.get("drive_location") or "").strip()
    cfg_path, run_base, _ = get_run_paths(row)

    print(f"\n=== {run_id} | env={env_kind} | host/account={row.get('account_or_host')} ===", flush=True)
    print(f"  config: {cfg_path}", flush=True)
    print(f"  drive : {drive_location}", flush=True)

    if env_kind == "server":
        exists, err = drive_file_exists(drive_location)
        if exists:
            print("  Trạng thái: FINISHED (đã có file trên Drive)", flush=True)
            if status_only:
                return "finished"
            try:
                target = download_and_extract(drive_location, run_base, run_id)
                update_summary(run_id, env_kind, status="finished", downloaded="yes")
                print(f"  Đã tải về: {target}", flush=True)
                return "downloaded"
            except Exception as exc:
                print(f"  [ERROR] Tải/giải nén lỗi: {exc}", flush=True)
                update_summary(run_id, env_kind, status="finished_download_error")
                return "error"
        # Chưa có Drive: kiểm tra process trên server
        running = ssh_process_running(row)
        if running:
            print("  Trạng thái: RUNNING (process đang chạy trên server)", flush=True)
            update_summary(run_id, env_kind, status="running")
            return "running"
        print("  Trạng thái: KHÔNG có file Drive và không thấy process (có thể lỗi/chưa chạy)", flush=True)
        update_summary(run_id, env_kind, status="not_running_no_drive")
        return "not_found"
    elif env_kind == "kaggle":
        location = row.get("run_location", "")
        if "kaggle:" not in location or "/" not in location.split("kaggle:", 1)[1]:
            print("  [ERROR] run_location không đúng dạng kaggle:<username>/<slug>", flush=True)
            return "unknown"
        rest = location.split("kaggle:", 1)[1]
        username, slug = rest.split("/", 1)
        if kaggle_cache is not None:
            mapping = kaggle_cache
        else:
            mapping = {}
        kaggle_env = mapping.get(username)
        if kaggle_env is None:
            print(f"  Không tìm thấy token trong .env cho username '{username}'", flush=True)
            return "unknown"
        st, raw = kaggle_kernel_status(kaggle_env, username, slug)
        print(f"  Kaggle kernel {username}/{slug}: {st}", flush=True)
        if st == "complete":
            exists, err = drive_file_exists(drive_location)
            if not exists:
                print(f"  Kernel complete nhưng chưa thấy file Drive ({err or 'not found'})", flush=True)
                update_summary(run_id, env_kind, status="complete_no_drive")
                return "complete_no_drive"
            print("  Trạng thái: FINISHED (đã có file trên Drive)", flush=True)
            if status_only:
                return "finished"
            try:
                target = download_and_extract(drive_location, run_base, run_id)
                update_summary(run_id, env_kind, status="finished", downloaded="yes")
                print(f"  Đã tải về: {target}", flush=True)
                return "downloaded"
            except Exception as exc:
                print(f"  [ERROR] Tải/giải nén lỗi: {exc}", flush=True)
                update_summary(run_id, env_kind, status="finished_download_error")
                return "error"
        if st == "error":
            update_summary(run_id, env_kind, status="failed")
            return "error"
        if st == "cancelled":
            update_summary(run_id, env_kind, status="cancelled")
            return "cancelled"
        if st == "not_found":
            update_summary(run_id, env_kind, status="not_found")
            return "not_found"
        if st == "running":
            update_summary(run_id, env_kind, status="running")
            return "running"
        print(f"  Raw status: {raw[:300]}", flush=True)
        return st
    else:
        print(f"  Bỏ qua environment không hỗ trợ: {env_kind}", flush=True)
        return "skipped"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--environment", choices=["server", "kaggle"], default=None)
    parser.add_argument("--status-only", action="store_true", help="Chỉ kiểm tra, không tải về")
    parser.add_argument("--all", action="store_true", help="Kiểm tra cả các run đã downloaded=yes")
    args = parser.parse_args()

    rows = read_rows()
    if not rows:
        print("Không có run nào trong runs_summary.csv")
        return
    if args.run_id:
        rows = [r for r in rows if r.get("run_id") == args.run_id]
    if args.environment:
        rows = [r for r in rows if r.get("environment") == args.environment]
    if not args.all and not args.status_only:
        rows = [r for r in rows if (r.get("downloaded") or "").lower() != "yes"]
    if not rows:
        print("Không có run phù hợp để kiểm tra.")
        return

    kaggle_cache = None
    if any(r.get("environment") == "kaggle" for r in rows):
        mapping, tmp_dir = build_kaggle_env_by_username()
        kaggle_cache = mapping

    results = {}
    for row in rows:
        res = check_row(row, status_only=args.status_only, kaggle_cache=kaggle_cache)
        results[row["run_id"]] = res
    print("\n=== TÓM TẮT ===")
    for rid, st in results.items():
        print(f"  {rid}: {st}")


if __name__ == "__main__":
    main()
