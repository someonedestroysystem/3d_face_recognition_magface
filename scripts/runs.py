#!/usr/bin/env python3
"""Quản lý metadata các run: tổng hợp manifest và đánh dấu đã download.

Ví dụ:
    python scripts/runs.py sync
    python scripts/runs.py mark-downloaded <run_id> --local-path runs/photometric_db_new/<run_id>
"""

import argparse
import csv
import datetime
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_ROOT = PROJECT_ROOT / "runs"
DEFAULT_MANIFEST = PROJECT_ROOT / "runs_manifest.csv"

FIELDS = [
    "run_id",
    "dataset",
    "experiment",
    "origin_kind",
    "origin_detail",
    "remote_ref",
    "storage_type",
    "drive_path",
    "uploaded",
    "downloaded",
    "downloaded_at",
    "local_path",
]


def _now_iso():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _iter_run_jsons(runs_root):
    runs_root = Path(runs_root)
    if not runs_root.exists():
        return []
    return sorted(runs_root.glob("*/*/run.json"))


def _row_from_meta(meta):
    origin = meta.get("origin") or {}
    storage = meta.get("storage") or {}
    artifacts = meta.get("artifacts") or {}
    return {
        "run_id": meta.get("run_id", ""),
        "dataset": meta.get("dataset", ""),
        "experiment": meta.get("experiment", ""),
        "origin_kind": origin.get("kind", ""),
        "origin_detail": origin.get("detail", ""),
        "remote_ref": origin.get("ref", ""),
        "storage_type": storage.get("type", ""),
        "drive_path": storage.get("drive_path") or "",
        "uploaded": storage.get("uploaded", False),
        "downloaded": artifacts.get("downloaded", False),
        "downloaded_at": artifacts.get("downloaded_at") or "",
        "local_path": artifacts.get("local_path") or "",
    }


def sync_manifest(runs_root=None, manifest_path=None):
    runs_root = Path(runs_root or DEFAULT_RUNS_ROOT)
    manifest_path = Path(manifest_path or DEFAULT_MANIFEST)
    rows = []
    for path in _iter_run_jsons(runs_root):
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[warn] Bỏ qua {path}: {exc}", file=sys.stderr)
            continue
        rows.append(_row_from_meta(meta))

    rows.sort(key=lambda r: (r["dataset"], r["run_id"]))
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[sync] {len(rows)} run -> {manifest_path}")
    return rows


def find_run_meta(run_id, runs_root=None):
    runs_root = Path(runs_root or DEFAULT_RUNS_ROOT)
    matches = list(runs_root.glob(f"*/*/{run_id}/run.json")) + list(
        runs_root.glob(f"*/{run_id}/run.json")
    )
    if not matches:
        raise SystemExit(f"Không tìm thấy run_id={run_id} trong {runs_root}")
    return matches[0]


def mark_downloaded(run_id, local_path=None, runs_root=None, manifest_path=None):
    path = find_run_meta(run_id, runs_root)
    meta = json.loads(path.read_text(encoding="utf-8"))
    artifacts = meta.setdefault("artifacts", {})
    artifacts["downloaded"] = True
    artifacts["downloaded_at"] = _now_iso()
    if local_path:
        artifacts["local_path"] = str(Path(local_path).expanduser())
    elif not artifacts.get("local_path"):
        artifacts["local_path"] = str(path.parent)
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    sync_manifest(runs_root=runs_root, manifest_path=manifest_path)
    print(f"[mark] {run_id} downloaded=true local_path={artifacts['local_path']}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sync = sub.add_parser("sync", help="Quét run.json và ghi runs_manifest.csv")
    p_sync.add_argument("--runs-root", default=str(DEFAULT_RUNS_ROOT))
    p_sync.add_argument("--manifest", default=str(DEFAULT_MANIFEST))

    p_mark = sub.add_parser("mark-downloaded", help="Đánh dấu run đã tải về máy")
    p_mark.add_argument("run_id")
    p_mark.add_argument("--local-path", default=None)
    p_mark.add_argument("--runs-root", default=str(DEFAULT_RUNS_ROOT))
    p_mark.add_argument("--manifest", default=str(DEFAULT_MANIFEST))

    args = parser.parse_args()
    if args.cmd == "sync":
        sync_manifest(args.runs_root, args.manifest)
    elif args.cmd == "mark-downloaded":
        mark_downloaded(args.run_id, args.local_path, args.runs_root, args.manifest)


if __name__ == "__main__":
    main()
