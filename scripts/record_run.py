#!/usr/bin/env python3
"""Ghi 1 dòng vào runs_summary.csv để nhớ run được chạy ở đâu."""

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
    parser.add_argument("--downloaded", default="no")
    args = parser.parse_args()

    new_file = not SUMMARY.exists()
    with SUMMARY.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(
            {
                "run_id": args.run_id,
                "environment": args.environment,
                "account_or_host": args.account_or_host,
                "config": args.config,
                "run_location": args.run_location,
                "drive_location": args.drive_location,
                "status": args.status,
                "downloaded": args.downloaded,
                "started_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            }
        )
    print(f"[summary] {SUMMARY}")


if __name__ == "__main__":
    main()
