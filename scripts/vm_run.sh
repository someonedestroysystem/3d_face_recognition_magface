#!/usr/bin/env bash
# Chạy 1 config trên VM qua SSH, upload kết quả lên Google Drive rồi xóa run khỏi VM.
#
# Cách dùng:
#   ./scripts/vm_run.sh <user@host> configs/photometric_db_new/single_albedo_iresnet18.yaml
#
# Biến môi trường:
#   REMOTE_ROOT         thư mục project trên VM (mặc định: fr_workspace)
#   REMOTE_DATASET_DIR  đường dẫn dataset trên VM (mặc định dùng dataset_dir trong config)
#   REMOTE_PYTHON       python trên VM (mặc định: python3)
#   DRIVE_REMOTE        remote rclone trên VM (mặc định: gdrive)
#   DRIVE_BASE          thư mục đích trên Drive (mặc định: runs)
#   SYNC_DATA=1         đồng bộ luôn dataset_dir từ local lên VM
#   RUN_ID              để tự đặt run id

set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <user@host> <config.yaml>" >&2
  exit 1
fi

VM_HOST="$1"
CONFIG="$2"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DATASET=$(python3 - "$CONFIG" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
print(c.get("dataset") or c.get("dataset_name") or "dataset")
PY
)
EXP=$(python3 - "$CONFIG" <<'PY'
import sys, os, yaml
c = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
print(c.get("experiment") or os.path.splitext(os.path.basename(sys.argv[1]))[0])
PY
)
DATASET_DIR_LOCAL=$(python3 - "$CONFIG" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
print(c.get("dataset_dir", "Photometric_DB_New"))
PY
)

RUN_ID="${RUN_ID:-${EXP}_$(date +%Y%m%d-%H%M%S)}"
REMOTE_ROOT="${REMOTE_ROOT:-fr_workspace}"
REMOTE_PYTHON="${REMOTE_PYTHON:-python3}"
DRIVE_REMOTE="${DRIVE_REMOTE:-gdrive}"
DRIVE_BASE="${DRIVE_BASE:-runs}"
REMOTE_DATASET_DIR="${REMOTE_DATASET_DIR:-}"

echo "[vm] host=$VM_HOST config=$CONFIG run_id=$RUN_ID dataset=$DATASET"

ssh "$VM_HOST" "mkdir -p '$REMOTE_ROOT'"

rsync -az \
  --exclude '.git' \
  --exclude 'runs' \
  --exclude 'runs_manifest.csv' \
  --exclude 'Photometric_DB*' \
  --exclude 'data*' \
  --exclude 'tmp' \
  --exclude 'experiments' \
  --exclude 'doc' \
  --exclude '__pycache__' \
  --exclude '*.pth' \
  --exclude '*.pyc' \
  "$ROOT/" "$VM_HOST:$REMOTE_ROOT/"

if [ "${SYNC_DATA:-0}" = "1" ]; then
  echo "[vm] rsync dataset $DATASET_DIR_LOCAL -> $REMOTE_ROOT/$DATASET_DIR_LOCAL"
  rsync -az --exclude '__pycache__' "$ROOT/$DATASET_DIR_LOCAL/" "$VM_HOST:$REMOTE_ROOT/$DATASET_DIR_LOCAL/"
fi

TRAIN_CMD="cd '$REMOTE_ROOT' && $REMOTE_PYTHON scripts/train_from_config.py --config '$CONFIG' --run-id '$RUN_ID' --runs-root runs --origin-kind vm --origin-detail '$VM_HOST' --origin-ref 'runs/$DATASET/$RUN_ID'"
if [ -n "$REMOTE_DATASET_DIR" ]; then
  TRAIN_CMD="$TRAIN_CMD --dataset-dir '$REMOTE_DATASET_DIR'"
fi
ssh "$VM_HOST" "set -e; $TRAIN_CMD"

# Upload Drive từ VM
ssh "$VM_HOST" "set -e; cd '$REMOTE_ROOT' && $REMOTE_PYTHON scripts/upload_drive.py --run-dir 'runs/$DATASET/$RUN_ID' --remote '$DRIVE_REMOTE' --remote-base '$DRIVE_BASE'"

# Đưa metadata nhỏ về local để biết run nằm trên Drive
LOCAL_RUN_DIR="$ROOT/runs/$DATASET/$RUN_ID"
mkdir -p "$LOCAL_RUN_DIR"
scp "$VM_HOST:$REMOTE_ROOT/runs/$DATASET/$RUN_ID/run.json" "$LOCAL_RUN_DIR/run.json"

# Xóa run khỏi VM sau khi upload + lấy metadata thành công
ssh "$VM_HOST" "set -e; rm -rf '$REMOTE_ROOT/runs/$DATASET/$RUN_ID'"

python3 "$ROOT/scripts/runs.py" sync

echo "[vm] Xong. Run nằm trên Drive: $DRIVE_BASE/$DATASET/$RUN_ID.tar.gz"
echo "[vm] Tải về rồi đánh dấu:"
echo "     python scripts/runs.py mark-downloaded $RUN_ID --local-path $LOCAL_RUN_DIR"
