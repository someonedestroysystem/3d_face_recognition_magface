#!/usr/bin/env bash
# Chạy nền trên server: tải dataset từ Kaggle -> train -> upload Drive -> xóa dataset + run.
# Chỉ cần bấm rồi tắt máy; kết quả sẽ có trên Drive sau khi train xong.
#
# Cách dùng:
#   ./scripts/run_server.sh configs/photometric_db_new/single_albedo_iresnet18.yaml
#   ./scripts/run_server.sh hpc configs/...                         # dùng alias ssh
#   ./scripts/run_server.sh user@host configs/...                   # server khác
# Cấu hình SSH_HOST trong .env (có thể là "hpc" hoặc "user@host").
# SSH_REMOTE_ROOT trong .env (ví dụ /home/hpc/test1).
# Tùy chọn: REMOTE_CONDA_ENV=torch (tự nhận nếu có env torch), REMOTE_CONDA_SH.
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
  echo "Usage: $0 <config.yaml>  (SSH_HOST trong .env) hoặc $0 <host> <config.yaml>" >&2
  exit 1
fi

if [ -z "${VM_HOST:-}" ]; then
  echo "Thiếu SSH_HOST (thêm vào .env hoặc truyền host/alias)" >&2
  exit 1
fi

REMOTE_ROOT="${REMOTE_ROOT:-${SSH_REMOTE_ROOT:-fr_workspace}}"
REMOTE_CONDA_ENV="${REMOTE_CONDA_ENV:-}"
REMOTE_CONDA_SH="${REMOTE_CONDA_SH:-/opt/anaconda3/etc/profile.d/conda.sh}"
KAGGLE_DATA_DATASET="${KAGGLE_DATA_DATASET:-sullyvan2002/photometric-db-new}"

KAGGLE_TOKEN="${KAGGLE_1_TOKEN:-${KAGGLE_2_TOKEN:-${KAGGLE_3_TOKEN:-${KAGGLE_4_TOKEN:-${KAGGLE_5_TOKEN:-}}}}}"
if [ -z "$KAGGLE_TOKEN" ]; then
  echo "Thiếu Kaggle API token trong .env (KAGGLE_1_TOKEN...) để server tải dataset" >&2
  exit 1
fi

LOCAL_RCLONE="$(command -v rclone || true)"
LOCAL_RCLONE_CONF="${RCLONE_CONFIG_PATH:-$HOME/.config/rclone/rclone.conf}"
if [ -z "$LOCAL_RCLONE" ] || [ ! -f "$LOCAL_RCLONE_CONF" ]; then
  echo "Thiếu rclone local hoặc file config ($LOCAL_RCLONE_CONF)" >&2
  exit 1
fi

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

echo "[server] host=$VM_HOST config=$CONFIG run_id=$RUN_ID mode=$MODE root=$REMOTE_ROOT"

ssh "$VM_HOST" "mkdir -p '$REMOTE_ROOT' '$REMOTE_ROOT/bin'"
rsync -az \
  --exclude '__pycache__' --exclude '*.pyc' \
  "$ROOT/going_modular" "$ROOT/configs" "$ROOT/requirements.txt" \
  "$VM_HOST:$REMOTE_ROOT/"

# Đảm bảo server có rclone và config Drive (đặt trong REMOTE_ROOT, không đụng thư mục khác)
REMOTE_RCLONE="$(ssh "$VM_HOST" "command -v rclone 2>/dev/null || true" | tr -d '\r' | tail -1)"
if [ -z "$REMOTE_RCLONE" ]; then
  scp "$LOCAL_RCLONE" "$VM_HOST:$REMOTE_ROOT/bin/rclone" >/dev/null
  ssh "$VM_HOST" "chmod +x '$REMOTE_ROOT/bin/rclone'"
  REMOTE_RCLONE="$REMOTE_ROOT/bin/rclone"
fi
scp "$LOCAL_RCLONE_CONF" "$VM_HOST:$REMOTE_ROOT/.rclone.conf" >/dev/null
ssh "$VM_HOST" "chmod 600 '$REMOTE_ROOT/.rclone.conf'"

# Script chạy nền trên server
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
REMOTE_SCRIPT="$TMP_DIR/run_remote.sh"
cat > "$REMOTE_SCRIPT" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export KAGGLE_API_TOKEN='$KAGGLE_TOKEN'
export RCLONE_CONFIG='$REMOTE_ROOT/.rclone.conf'
cd '$REMOTE_ROOT'

if [ -n '$REMOTE_CONDA_ENV' ]; then
  source '$REMOTE_CONDA_SH' && conda activate '$REMOTE_CONDA_ENV'
elif [ -d "\$HOME/.conda/envs/torch" ] && [ -f '$REMOTE_CONDA_SH' ]; then
  source '$REMOTE_CONDA_SH' && conda activate torch
fi

ROOT='$REMOTE_ROOT'
RUN_DIR="\$ROOT/$RUN_BASE/$RUN_ID"
LOG="\$ROOT/$RUN_BASE/$RUN_ID.log"
DL_DIR="\$ROOT/_datasets/$RUN_ID"
CFG_DIR="\$ROOT/_kaggle_cfg/$RUN_ID"
mkdir -p "\$ROOT/$RUN_BASE" "\$DL_DIR" "\$CFG_DIR"
export KAGGLE_CONFIG_DIR="\$CFG_DIR"
cleanup() {
  rm -rf "\$DL_DIR" "\$CFG_DIR" || true
}
trap cleanup EXIT

if ! (
  kaggle datasets download -d '$KAGGLE_DATA_DATASET' -p "\$DL_DIR" --unzip
  rm -f "\$DL_DIR"/*.zip
  DATASET_DIR=\$(find "\$DL_DIR" -maxdepth 4 -name train_set.csv | head -1 | xargs -r dirname)
  if [ -z "\$DATASET_DIR" ]; then echo "Không tìm thấy train_set.csv trong dataset tải về"; exit 1; fi
  python -m going_modular.runners.$MODE --config '$CONFIG' --run-id '$RUN_ID' --environment server --dataset-dir "\$DATASET_DIR"
) > "\$LOG" 2>&1; then
  echo "TRAIN FAILED" >> "\$LOG"
  exit 1
fi

cp "\$LOG" "\$RUN_DIR/train.log"
ARCHIVE="\$ROOT/$RUN_BASE/$RUN_ID.tar.gz"
tar -czf "\$ARCHIVE" -C "\$ROOT/$RUN_BASE" '$RUN_ID'
'$REMOTE_RCLONE' copyto "\$ARCHIVE" '$GDRIVE/$RUN_ID.tar.gz'

# Xóa sạch toàn bộ nội dung thư mục làm việc trên server (để lại thư mục rỗng)
find "\$ROOT" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
EOF

scp "$REMOTE_SCRIPT" "$VM_HOST:$REMOTE_ROOT/_run_$RUN_ID.sh" >/dev/null
ssh "$VM_HOST" "chmod +x '$REMOTE_ROOT/_run_$RUN_ID.sh' && nohup setsid bash '$REMOTE_ROOT/_run_$RUN_ID.sh' > '$REMOTE_ROOT/_run_$RUN_ID.out' 2>&1 < /dev/null & echo \$!"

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
