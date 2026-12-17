#!/usr/bin/env bash
# Chạy thực nghiệm trên máy local. Kết quả lưu tại run_dir (không upload Drive).
# Cách dùng: ./scripts/run_local.sh configs/photometric_db_new/single_albedo_iresnet18.yaml
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <config.yaml>" >&2
  exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
CONFIG="$1"
MODE="$(python3 -c "import sys,yaml; c=yaml.safe_load(open(sys.argv[1]))['CONFIGURATION']; print('concat' if ('checkpoint_1' in c or 'type_1' in c) else 'single')" "$CONFIG")"

python3 -m "going_modular.runners.${MODE}" --config "$CONFIG" --environment local
