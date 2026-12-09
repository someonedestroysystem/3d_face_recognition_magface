#!/usr/bin/env python3
"""Liệt kê toàn bộ mẫu có Pose == 2 trong train_set.csv.

Cách dùng (chạy từ thư mục gốc project):
    python preprocess/list_pose2.py
    python preprocess/list_pose2.py --csv Photometric_DB_New/train_set.csv --pose 2

Mặc định in ra toàn bộ trường của từng mẫu và lưu file CSV:
    Photometric_DB_New/pose2_samples.csv
"""

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(
        description="Liệt kê các mẫu có Pose bằng giá trị chỉ định."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT / "Photometric_DB_New" / "train_set.csv",
        help="Đường dẫn file CSV cần đọc (mặc định: Photometric_DB_New/train_set.csv)",
    )
    parser.add_argument(
        "--pose",
        type=int,
        default=2,
        help="Giá trị Pose cần lọc (mặc định: 2)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="File CSV đầu ra (mặc định: cùng thư mục với --csv, tên pose{N}_samples.csv)",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    if "Pose" not in df.columns:
        raise SystemExit(f"File {args.csv} không có cột 'Pose'. Columns: {list(df.columns)}")

    subset = df[df["Pose"] == args.pose].reset_index(drop=True)

    print(f"File       : {args.csv}")
    print(f"Tổng mẫu   : {len(df)}")
    print(f"Pose == {args.pose}: {len(subset)} mẫu")
    print(f"Số ID      : {subset['id'].nunique() if len(subset) else 0}")
    print()

    if subset.empty:
        print(f"Không có mẫu nào có Pose == {args.pose}.")
        return

    # In toàn bộ dòng/cột, không cắt bớt
    with pd.option_context(
        "display.max_rows", None,
        "display.max_columns", None,
        "display.width", None,
        "display.max_colwidth", None,
    ):
        print(subset.to_string(index=False))

    out_path = args.out or args.csv.with_name(f"pose{args.pose}_samples.csv")
    subset.to_csv(out_path, index=False)
    print(f"\nĐã lưu danh sách đầy đủ vào: {out_path}")


if __name__ == "__main__":
    main()
