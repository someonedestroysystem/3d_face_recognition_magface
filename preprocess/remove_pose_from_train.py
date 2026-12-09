#!/usr/bin/env python3
"""Loại bỏ các mẫu có Pose == N khỏi train_set.csv (mặc định N=2).

Cách dùng (chạy từ thư mục gốc project):
    python preprocess/remove_pose_from_train.py --dry-run   # xem trước
    python preprocess/remove_pose_from_train.py             # thực hiện

Mặc định:
    - Đọc  : Photometric_DB_New/train_set.csv
    - Backup: Photometric_DB_New/train_set_before_remove_pose.csv
    - Lưu các mẫu bị bỏ: Photometric_DB_New/pose2_removed.csv
    - Cập nhật luôn bản mirror preprocess/multi/train_set.csv (nếu có)
"""

import argparse
import shutil
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(
        description="Loại bỏ các mẫu có Pose bằng giá trị chỉ định khỏi train set."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT / "Photometric_DB_New" / "train_set.csv",
        help="File train CSV cần lọc",
    )
    parser.add_argument(
        "--pose",
        type=int,
        default=2,
        help="Giá trị Pose cần loại bỏ (mặc định: 2)",
    )
    parser.add_argument(
        "--backup",
        type=Path,
        default=None,
        help="File backup (mặc định: <csv>_before_remove_pose.csv)",
    )
    parser.add_argument(
        "--removed-out",
        type=Path,
        default=None,
        help="File lưu các mẫu bị loại (mặc định: pose{N}_removed.csv)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ in thống kê, không ghi file",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    if "Pose" not in df.columns:
        raise SystemExit(f"File {args.csv} không có cột 'Pose'. Columns: {list(df.columns)}")

    mask = df["Pose"] == args.pose
    removed = df[mask].reset_index(drop=True)
    kept = df[~mask].reset_index(drop=True)

    ids_before = set(df["id"])
    ids_after = set(kept["id"])
    lost_ids = sorted(ids_before - ids_after)

    print(f"File           : {args.csv}")
    print(f"Trước          : {len(df)} mẫu, {df['id'].nunique()} ID")
    print(f"Loại bỏ Pose={args.pose}: {len(removed)} mẫu, {removed['id'].nunique() if len(removed) else 0} ID")
    print(f"Sau            : {len(kept)} mẫu, {kept['id'].nunique()} ID")
    print(f"ID mất hoàn toàn: {lost_ids if lost_ids else 'không có'}")
    print(f"Pose còn lại   : {kept['Pose'].value_counts().sort_index().to_dict()}")

    if args.dry_run:
        print("\n[dry-run] Không ghi file.")
        return

    backup = args.backup or args.csv.with_name(
        args.csv.stem + "_before_remove_pose.csv"
    )
    if backup.exists():
        print(f"\nBackup đã tồn tại, không ghi đè: {backup}")
    else:
        shutil.copy2(args.csv, backup)
        print(f"\nĐã backup: {backup}")

    kept.to_csv(args.csv, index=False)
    print(f"Đã ghi train mới: {args.csv}")

    removed_out = args.removed_out or args.csv.with_name(
        f"pose{args.pose}_removed.csv"
    )
    removed.to_csv(removed_out, index=False)
    print(f"Đã lưu mẫu bị loại: {removed_out}")

    # Cập nhật bản mirror trong preprocess/multi nếu tồn tại
    mirror = PROJECT_ROOT / "preprocess" / "multi" / "train_set.csv"
    if mirror.exists() and mirror.resolve() != args.csv.resolve():
        kept.to_csv(mirror, index=False)
        print(f"Đã cập nhật mirror: {mirror}")


if __name__ == "__main__":
    main()
