#!/usr/bin/env bash
# Chạy trên server qua SSH, upload kết quả lên Google Drive (rclone) rồi xóa run khỏi server.
# Cách dùng: ./scripts/run_server.sh user@host configs/photometric_db_new/single_albedo_iresnet18.yaml
# Yêu cầu: server có python3 + môi trường train, rclone đã cấu hình remote (mặc định gdrive).
# Có thể đặt: REMOTE_ROOT=fr_workspace REMOTE_DATASET_DIR=/path/tren/server REMOTE_PYTHON=python3
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <user@host> <config.yaml>" >&2
  exit 1
fi

VM_HOST="$1"
CONFIG="$2"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="$(python3 -c "import sys,yaml; c=yaml.safe_load(open(sys.argv[1]))['CONFIGURATION']; print('concat' if ('checkpoint_1' in c or 'type_1' in c) else 'single')" "$CONFIG")"
EXP="$(basename "$CONFIG" .yaml)"
RUN_ID="${RUN_ID:-${EXP}_$(date +%Y%m%d-%H%M%S)}"
REMOTE_ROOT="${REMOTE_ROOT:-fr_workspace}"
REMOTE_PYTHON="${REMOTE_PYTHON:-python3}"
REMOTE_DATASET_DIR="${REMOTE_DATASET_DIR:-}"

read -r RUN_BASE GDRIVE_RAW < <(python3 - "$CONFIG" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
print(c.get("run_dir", "runs"), c.get("gdrive_dir", "gdrive:runs"))
PY
)
GDRIVE="${GDRIVE_RAW%/}"

echo "[server] host=$VM_HOST config=$CONFIG run_id=$RUN_ID mode=$MODE"

ssh "$VM_HOST" "mkdir -p '$REMOTE_ROOT'"
rsync -az \
  --exclude '__pycache__' --exclude '*.pyc' \
  "$ROOT/going_modular" "$ROOT/configs" "$ROOT/requirements.txt" \
  "$VM_HOST:$REMOTE_ROOT/"

TRAIN_CMD="cd '$REMOTE_ROOT' && $REMOTE_PYTHON -m going_modular.runners.${MODE} --config '$CONFIG' --run-id '$RUN_ID' --environment server"
if [ -n "$REMOTE_DATASET_DIR" ]; then
  TRAIN_CMD="$TRAIN_CMD --dataset-dir '$REMOTE_DATASET_DIR'"
fi
ssh "$VM_HOST" "set -e; $TRAIN_CMD"

REMOTE_RUN_DIR="$REMOTE_ROOT/$RUN_BASE/$RUN_ID"
# Upload lên Drive (rclone trên server)
ssh "$VM_HOST" "set -e; rclone copy '$REMOTE_RUN_DIR' '$GDRIVE/$RUN_ID'"

# Lưu metadata nhỏ về local rồi xóa run khỏi server
mkdir -p "$ROOT/$RUN_BASE/$RUN_ID"
scp "$VM_HOST:$REMOTE_RUN_DIR/run_info.json" "$ROOT/$RUN_BASE/$RUN_ID/run_info.json"
ssh "$VM_HOST" "set -e; rm -rf '$REMOTE_RUN_DIR'"

echo "[server] Xong. Kết quả trên Drive: $GDRIVE/$RUN_ID"
echo "[server] Metadata local: $ROOT/$RUN_BASE/$RUN_ID/run_info.json"
