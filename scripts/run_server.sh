#!/usr/bin/env bash
# Chạy nền trên server: train -> upload Google Drive -> xóa run khỏi server.
# Chỉ cần bấm rồi tắt máy; kết quả sẽ có trên Drive sau khi train xong.
#
# Cách dùng:
#   ./scripts/run_server.sh configs/photometric_db_new/single_albedo_iresnet18.yaml
#   (hoặc ./scripts/run_server.sh user@host <config.yaml>)
# Cấu hình SSH_HOST trong .env; tùy chọn REMOTE_DATASET_DIR trong .env.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [ -f "$ROOT/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  . "$ROOT/.env"
  set +a
fi

if [ "$#" -eq 1 ]; then
  VM_HOST="${SSH_HOST:-}"
  CONFIG="$1"
elif [ "$#" -ge 2 ]; then
  VM_HOST="$1"
  CONFIG="$2"
else
  echo "Usage: $0 <config.yaml>  (SSH_HOST trong .env) hoặc $0 <user@host> <config.yaml>" >&2
  exit 1
fi

if [ -z "${VM_HOST:-}" ]; then
  echo "Thiếu SSH_HOST (thêm vào .env hoặc truyền user@host)" >&2
  exit 1
fi

INIT_DIR="${REMOTE_ROOT:-${SSH_REMOTE_ROOT:-fr_workspace}}"
REMOTE_ROOT="$INIT_DIR"
REMOTE_PYTHON="${REMOTE_PYTHON:-python3}"
REMOTE_DATASET_DIR="${REMOTE_DATASET_DIR:-}"

MODE="$(python3 -c "import sys,yaml; c=yaml.safe_load(open(sys.argv[1]))['CONFIGURATION']; print('concat' if ('checkpoint_1' in c or 'type_1' in c) else 'single')" "$CONFIG")"
EXP="$(basename "$CONFIG" .yaml)"
RUN_ID="${RUN_ID:-${EXP}_$(date +%Y%m%d-%H%M%S)}"

read -r RUN_BASE GDRIVE_RAW < <(python3 - "$CONFIG" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
print(c.get("run_dir", "runs"), c.get("gdrive_dir", "gdrive:runs"))
PY
)
GDRIVE="${GDRIVE_RAW%/}"
DATASET_ARG=""
if [ -n "$REMOTE_DATASET_DIR" ]; then
  DATASET_ARG="--dataset-dir '$REMOTE_DATASET_DIR'"
fi

echo "[server] host=$VM_HOST config=$CONFIG run_id=$RUN_ID mode=$MODE"

ssh "$VM_HOST" "mkdir -p '$REMOTE_ROOT'"
rsync -az \
  --exclude '__pycache__' --exclude '*.pyc' \
  "$ROOT/going_modular" "$ROOT/configs" "$ROOT/requirements.txt" \
  "$VM_HOST:$REMOTE_ROOT/"

# Script chạy nền trên server
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
REMOTE_SCRIPT="$TMP_DIR/run_remote.sh"
cat > "$REMOTE_SCRIPT" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd '$REMOTE_ROOT'
mkdir -p '$RUN_BASE'
LOG='$RUN_BASE/$RUN_ID.log'
if ! $REMOTE_PYTHON -m going_modular.runners.$MODE --config '$CONFIG' --run-id '$RUN_ID' --environment server $DATASET_ARG > "\$LOG" 2>&1; then
  echo "TRAIN FAILED" >> "\$LOG"
  exit 1
fi
cp "\$LOG" '$RUN_BASE/$RUN_ID/train.log'
ARCHIVE='$RUN_BASE/$RUN_ID.tar.gz'
tar -czf "\$ARCHIVE" -C '$RUN_BASE' '$RUN_ID'
rclone copyto "\$ARCHIVE" '$GDRIVE/$RUN_ID.tar.gz'
rm -rf '$RUN_BASE/$RUN_ID'
rm -f "\$ARCHIVE" "\$LOG" '$REMOTE_ROOT/_run_$RUN_ID.sh'
EOF

ssh "$VM_HOST" "mkdir -p '$REMOTE_ROOT'"
scp "$REMOTE_SCRIPT" "$VM_HOST:$REMOTE_ROOT/_run_$RUN_ID.sh" >/dev/null
ssh "$VM_HOST" "chmod +x '$REMOTE_ROOT/_run_$RUN_ID.sh' && nohup setsid bash '$REMOTE_ROOT/_run_$RUN_ID.sh' >/dev/null 2>&1 < /dev/null & echo \$!"

python3 "$ROOT/scripts/record_run.py" \
  --run-id "$RUN_ID" \
  --environment server \
  --account-or-host "$VM_HOST" \
  --config "$CONFIG" \
  --run-location "$VM_HOST:$REMOTE_ROOT/$RUN_BASE/$RUN_ID" \
  --drive-location "$GDRIVE/$RUN_ID.tar.gz" \
  --status launched

echo "[server] Đã gửi job nền. Có thể tắt máy."
echo "[server] Khi quay lại, kết quả nằm trên Drive: $GDRIVE/$RUN_ID.tar.gz"
echo "[server] Nhớ ghi vào: $ROOT/runs_summary.csv"
