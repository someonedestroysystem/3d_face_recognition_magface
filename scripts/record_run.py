#!/usr/bin/env python3
"""Ghi/cập nhật 1 dòng trong runs_summary.csv (upsert theo run_id + environment)."""

import argparse
import csv
import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "runs_summary.csv"
FIELDS = [
    "run_id",
    "environment",
    "account_or_host",
    "config",
    "run_location",
    "drive_location",
    "status",
    "downloaded",
    "started_at",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--environment", required=True)
    parser.add_argument("--account-or-host", default="")
    parser.add_argument("--config", default="")
    parser.add_argument("--run-location", default="")
    parser.add_argument("--drive-location", default="")
    parser.add_argument("--status", default="launched")
    parser.add_argument("--downloaded", default=None)
    args = parser.parse_args()

    rows = []
    if SUMMARY.exists():
        with SUMMARY.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    matched = False
    for row in rows:
        if row.get("run_id") == args.run_id and row.get("environment") == args.environment:
            matched = True
            row["account_or_host"] = args.account_or_host or row.get("account_or_host", "")
            row["config"] = args.config or row.get("config", "")
            row["run_location"] = args.run_location or row.get("run_location", "")
            row["drive_location"] = args.drive_location or row.get("drive_location", "")
            row["status"] = args.status
            if args.downloaded is not None:
                row["downloaded"] = args.downloaded
            if not row.get("started_at"):
                row["started_at"] = now
            break

    if not matched:
        row = {
            "run_id": args.run_id,
            "environment": args.environment,
            "account_or_host": args.account_or_host,
            "config": args.config,
            "run_location": args.run_location,
            "drive_location": args.drive_location,
            "status": args.status,
            "downloaded": args.downloaded if args.downloaded is not None else "no",
            "started_at": now,
        }
        rows.append(row)

    with SUMMARY.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in FIELDS})
    action = "updated" if matched else "appended"
    print(f"[summary] {action}: {SUMMARY}")


if __name__ == "__main__":
    main()
