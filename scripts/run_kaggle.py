#!/usr/bin/env python3
"""Push 1 training kernel lên Kaggle rồi thoát ngay (có thể tắt máy).

Xác thực bằng API token mới của Kaggle (KGAT_..., chỉ cần token, không cần username).
Token lấy từ .env: KAGGLE_1_TOKEN ... KAGGLE_5_TOKEN.
Nếu không truyền --account, script tự chọn account theo vòng (dựa trên
runs_summary.csv). Kernel tự upload kết quả lên Google Drive bằng rclone.

Cách dùng:
    python scripts/run_kaggle.py --config configs/photometric_db_new/single_albedo_iresnet18.yaml
    python scripts/run_kaggle.py --config ... --account 2
"""

import argparse
import base64
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"
SUMMARY = ROOT / "runs_summary.csv"


def load_env(path):
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_accounts():
    """Đọc account Kaggle từ .env.

    Ưu tiên token mới: KAGGLE_<n>_TOKEN (hoặc KAGGLE_TOKEN_<n>).
    Vẫn tương thích legacy: KAGGLE_<n>_USERNAME + KAGGLE_<n>_KEY.
    """
    accounts = {}
    for key, value in os.environ.items():
        m = re.match(r"^KAGGLE_?(\d+)_(TOKEN|USERNAME|KEY|LABEL)$", key)
        if m:
            idx, field = int(m.group(1)), m.group(2).lower()
        else:
            m = re.match(r"^KAGGLE_(TOKEN|USERNAME|KEY|LABEL)_(\d+)$", key)
            if not m:
                continue
            field, idx = m.group(1).lower(), int(m.group(2))
        accounts.setdefault(idx, {})[field] = value

    result = []
    for idx in sorted(accounts):
        acc = accounts[idx]
        if acc.get("token") or (acc.get("username") and acc.get("key")):
            result.append(
                {
                    "idx": idx,
                    "token": acc.get("token"),
                    "username": acc.get("username"),
                    "key": acc.get("key"),
                    "label": acc.get("label", ""),
                }
            )
    return result


def count_kaggle_runs():
    if not SUMMARY.exists():
        return 0
    try:
        with SUMMARY.open(encoding="utf-8") as f:
            return sum(1 for row in csv.DictReader(f) if row.get("environment") == "kaggle")
    except Exception:
        return 0


def run(cmd, env=None, check=True):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run(cmd, check=check, env=env)


def get_gpu_remaining_hours(env):
    res = subprocess.run(
        ["kaggle", "quota", "--format", "json"],
        capture_output=True,
        text=True,
        env=env,
    )
    if res.returncode != 0:
        msg = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(msg or f"kaggle quota exit {res.returncode}")
    data = json.loads(res.stdout)
    for item in data:
        if str(item.get("resource", "")).upper() == "GPU":
            raw = str(item.get("remaining", "")).strip().lower().replace("h", "")
            return float(raw)
    raise RuntimeError("Không đọc được GPU quota")


def wait_dataset_ready(user, slug, env, timeout=600):
    ref = f"{user}/{slug}"
    deadline = time.time() + timeout
    while time.time() < deadline:
        res = subprocess.run(
            ["kaggle", "datasets", "status", ref],
            capture_output=True,
            text=True,
            env=env,
        )
        out = (res.stdout + res.stderr).strip()
        low = out.lower()
        print(f"[dataset] {out}", flush=True)
        if res.returncode == 0 and ("ready" in low or "complete" in low):
            return
        if "not found" in low or "404" in low:
            # Dataset public/không phải owner: status API có thể 404, dùng files để kiểm tra
            chk = subprocess.run(
                ["kaggle", "datasets", "files", ref, "--page-size", "1"],
                capture_output=True,
                text=True,
                env=env,
            )
            if chk.returncode == 0:
                print(f"[dataset] {ref} sẵn sàng (kiểm tra bằng datasets files)", flush=True)
                return
            print(f"[warn] Không kiểm tra được trạng thái {ref}, tiếp tục.", flush=True)
            return
        if "error" in low:
            raise SystemExit(f"Dataset {ref} lỗi: {out}")
        time.sleep(5)
    raise SystemExit(f"Hết thời gian chờ dataset {ref} ready")


def make_kaggle_env(tmp_root, account):
    cfg_dir = tmp_root / f"kaggle_cfg_{account['idx']}"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for key in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
        env.pop(key, None)
    env["KAGGLE_CONFIG_DIR"] = str(cfg_dir)

    if account.get("token"):
        env["KAGGLE_API_TOKEN"] = account["token"]
    else:
        (cfg_dir / "kaggle.json").write_text(
            json.dumps({"username": account["username"], "key": account["key"]}),
            encoding="utf-8",
        )
        os.chmod(cfg_dir / "kaggle.json", 0o600)
        env["KAGGLE_USERNAME"] = account["username"]
        env["KAGGLE_KEY"] = account["key"]
    return env, cfg_dir


def resolve_username(account, env, cfg_dir):
    """Lấy username từ token mới (CLI introspect rồi cache lại)."""
    if account.get("username"):
        return account["username"]

    cache = cfg_dir / "access_token_cache.json"
    if cache.is_file():
        try:
            username = json.loads(cache.read_text(encoding="utf-8")).get("username")
            if username:
                return username
        except Exception:
            pass

    # CLI cũ (ví dụ 2.2.5) không ghi cache ra file: gọi KaggleApi để lấy username
    probe = (
        "from kaggle.api.kaggle_api_extended import KaggleApi\n"
        "api = KaggleApi()\n"
        "api.authenticate()\n"
        "print('__KAGGLE_USER__=' + str(api.config_values.get('username', '')))\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
    )
    for line in (res.stdout or "").splitlines():
        if line.startswith("__KAGGLE_USER__="):
            username = line.split("=", 1)[1].strip()
            if username:
                return username

    # Fallback: cache của CLI mới sau khi chạy 1 lệnh cần xác thực
    res_cli = subprocess.run(
        ["kaggle", "datasets", "list", "--page-size", "1"],
        capture_output=True,
        text=True,
        env=env,
    )
    if res_cli.returncode != 0:
        msg = (res_cli.stderr or res_cli.stdout or res.stderr or res.stdout or "").strip()
        raise SystemExit(f"Không xác thực được Kaggle API token: {msg}")
    if cache.is_file():
        try:
            username = json.loads(cache.read_text(encoding="utf-8")).get("username")
            if username:
                return username
        except Exception:
            pass
    raise SystemExit("Đã xác thực token nhưng không lấy được username từ Kaggle CLI")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--account", default=None, help="Số thứ tự (1..5) hoặc username trong .env")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--list-accounts", action="store_true", help="Liệt kê account/token -> username + GPU quota")
    args = parser.parse_args()

    load_env(ENV_FILE)
    accounts = load_accounts()
    if not accounts:
        raise SystemExit(
            "Chưa cấu hình KAGGLE_<n>_TOKEN trong .env "
            "(lấy token tại https://www.kaggle.com/settings/api)"
        )

    if args.list_accounts:
        with tempfile.TemporaryDirectory(prefix="kaggle_list_") as td:
            for acc in accounts:
                env_t, cfg_t = make_kaggle_env(Path(td), acc)
                try:
                    user = resolve_username(acc, env_t, cfg_t)
                    remaining = get_gpu_remaining_hours(env_t)
                    label = acc.get("label") or "-"
                    print(f"#{acc['idx']} | username={user} | label={label} | GPU còn {remaining:.2f}h")
                except Exception as exc:
                    print(f"#{acc['idx']} | lỗi: {exc}")
        return

    if not args.config:
        raise SystemExit("Thiếu --config (hoặc dùng --list-accounts)")

    tmp = Path(tempfile.mkdtemp(prefix="kaggle_run_"))
    record_status = None
    try:
        threshold = float(os.environ.get("MIN_KAGGLE_GPU_HOURS", "1.5") or 1.5)

        start_idx = 0
        if args.account is None:
            start_idx = count_kaggle_runs() % len(accounts)
        else:
            found_idx = None
            for i, acc in enumerate(accounts):
                if str(acc["idx"]) == str(args.account):
                    found_idx = i
                    break
            if found_idx is None and not str(args.account).isdigit():
                for i, acc in enumerate(accounts):
                    env_t, cfg_t = make_kaggle_env(tmp, acc)
                    try:
                        if resolve_username(acc, env_t, cfg_t) == args.account:
                            found_idx = i
                            break
                    except SystemExit:
                        continue
            if found_idx is None:
                raise SystemExit(f"Không tìm thấy account '{args.account}' trong .env")
            start_idx = found_idx

        ordered = accounts[start_idx:] + accounts[:start_idx]
        chosen = None
        env = None
        cfg_dir = None
        for acc in ordered:
            env_t, cfg_t = make_kaggle_env(tmp, acc)
            try:
                remaining = get_gpu_remaining_hours(env_t)
            except Exception as exc:
                print(f"[kaggle] account #{acc['idx']}: không lấy được quota ({exc}) -> bỏ qua", flush=True)
                continue
            print(f"[kaggle] account #{acc['idx']}: GPU còn {remaining:.2f}h", flush=True)
            if remaining <= threshold:
                print(
                    f"[kaggle] account #{acc['idx']} còn <= {threshold:g}h GPU -> bỏ qua",
                    flush=True,
                )
                continue
            chosen = acc
            env = env_t
            cfg_dir = cfg_t
            break
        if chosen is None:
            raise SystemExit(
                f"Không có account Kaggle nào còn trên {threshold:g}h GPU free. "
                "Bỏ qua hoặc thêm account khác vào .env."
            )
        idx = chosen["idx"]
        user = resolve_username(chosen, env, cfg_dir)
        label = chosen.get("label") or ""
        account_display = f"{user} ({label})" if label else user
        print(f"[kaggle] Dùng account #{idx}: username={user}" + (f" | label={label}" if label else ""), flush=True)

        config_path = Path(args.config)
        if not config_path.is_absolute():
            config_path = (ROOT / config_path).resolve()
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        conf = cfg["CONFIGURATION"]
        mode = "concat" if ("checkpoint_1" in conf or "type_1" in conf) else "single"
        experiment = config_path.stem
        run_id = args.run_id or f"{experiment}_{time.strftime('%Y%m%d-%H%M%S')}"
        config_rel = str(config_path.relative_to(ROOT))
        run_base = str(cfg.get("run_dir", "runs"))
        gdrive_dir = str(cfg.get("gdrive_dir", "gdrive:runs")).rstrip("/")
        data_ds = os.environ.get("KAGGLE_DATA_DATASET", "sullyvan2002/photometric-db-new")
        slug = f"fr-{experiment}".lower().replace("_", "-")[:50]

        def record_status(status):
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "record_run.py"),
                    "--run-id", run_id,
                    "--environment", "kaggle",
                    "--account-or-host", account_display,
                    "--config", args.config,
                    "--run-location", f"kaggle:{user}/{slug}",
                    "--drive-location", f"{gdrive_dir}/{run_id}.tar.gz",
                    "--status", status,
                ],
                check=False,
            )

        record_status("preparing")

        rclone_conf = Path(
            os.environ.get("RCLONE_CONFIG_PATH")
            or (Path.home() / ".config" / "rclone" / "rclone.conf")
        ).expanduser()
        if not rclone_conf.is_file():
            raise SystemExit(
                f"Không tìm thấy rclone config: {rclone_conf}. "
                "Cấu hình rclone hoặc set RCLONE_CONFIG_PATH trong .env"
            )
        rclone_b64 = base64.b64encode(rclone_conf.read_bytes()).decode("ascii")

        # 1. Code bundle -> Kaggle dataset fr-code
        zip_path = tmp / "fr_code.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for folder in ("going_modular", "configs"):
                for p in sorted((ROOT / folder).rglob("*")):
                    if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                        zf.write(p, p.relative_to(ROOT))
            zf.write(ROOT / "requirements.txt", "requirements.txt")

        code_ds = tmp / "code_dataset"
        code_ds.mkdir()
        shutil.copy2(zip_path, code_ds / "fr_code.zip")
        (code_ds / "dataset-metadata.json").write_text(
            json.dumps(
                {"title": "fr-code", "id": f"{user}/fr-code", "licenses": [{"name": "CC0-1.0"}]},
                indent=2,
            ),
            encoding="utf-8",
        )
        exists = subprocess.run(
            ["kaggle", "datasets", "files", f"{user}/fr-code"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        ).returncode == 0
        if exists:
            run(["kaggle", "datasets", "version", "-p", str(code_ds), "-m", f"update {run_id}"], env=env)
        else:
            run(["kaggle", "datasets", "create", "-p", str(code_ds)], env=env)
        wait_dataset_ready(user, "fr-code", env)
        if "/" in data_ds:
            data_owner, data_slug = data_ds.split("/", 1)
            wait_dataset_ready(data_owner, data_slug, env)

        # 2. Kernel entry: train rồi tự upload lên Drive bằng rclone
        kernel_dir = tmp / "kernel"
        kernel_dir.mkdir()
        entry = f'''import base64, glob, json, os, shutil, subprocess, sys, zipfile

os.chdir("/kaggle/working")
code_root = None
for root, dirs, files in os.walk("/kaggle/input"):
    if "going_modular" in dirs and "configs" in dirs:
        code_root = root
        break
if code_root:
    for name in os.listdir(code_root):
        src = os.path.join(code_root, name)
        dst = os.path.join("/kaggle/working", name)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
else:
    zip_paths = glob.glob("/kaggle/input/**/fr_code.zip", recursive=True)
    if not zip_paths:
        raise SystemExit("Không tìm thấy code trong /kaggle/input")
    with zipfile.ZipFile(zip_paths[0]) as zf:
        zf.extractall(".")

for module_name, package in (("yaml", "pyyaml"), ("OpenEXR", "openexr")):
    try:
        __import__(module_name)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", package], check=True)

rclone_conf_path = "/tmp/rclone.conf"
with open(rclone_conf_path, "wb") as f:
    f.write(base64.b64decode("{rclone_b64}"))
os.chmod(rclone_conf_path, 0o600)

subprocess.run(
    [sys.executable, "-m", "going_modular.runners.{mode}", "--config", "{config_rel}",
     "--run-id", "{run_id}", "--environment", "kaggle"],
    check=True,
)

def ensure_rclone():
    p = shutil.which("rclone")
    if p:
        return p
    subprocess.run(
        ["bash", "-c", "curl -fsSL https://downloads.rclone.org/rclone-current-linux-amd64.zip -o /tmp/rclone.zip && rm -rf /tmp/rclone && mkdir -p /tmp/rclone && unzip -q -o /tmp/rclone.zip -d /tmp/rclone"],
        check=True,
    )
    cands = glob.glob("/tmp/rclone/**/rclone", recursive=True)
    if not cands:
        raise SystemExit("Không tải được rclone")
    os.chmod(cands[0], 0o755)
    return cands[0]

rclone = ensure_rclone()
run_dir = os.path.join("/kaggle/working", "{run_base}", "{run_id}")
archive = os.path.join("/kaggle/working", "{run_id}.tar.gz")
import tarfile
with tarfile.open(archive, "w:gz") as tar:
    tar.add(run_dir, arcname="{run_id}")
dest = "{gdrive_dir}/{run_id}.tar.gz"
subprocess.run([rclone, "--config", rclone_conf_path, "copyto", archive, dest], check=True)
print("Uploaded to", dest)
'''
        (kernel_dir / "kernel_entry.py").write_text(entry, encoding="utf-8")
        (kernel_dir / "kernel-metadata.json").write_text(
            json.dumps(
                {
                    "id": f"{user}/{slug}",
                    "title": slug,
                    "code_file": "kernel_entry.py",
                    "language": "python",
                    "kernel_type": "script",
                    "is_private": True,
                    "enable_gpu": True,
                    "enable_internet": True,
                    "dataset_sources": [f"{user}/fr-code", data_ds],
                    "competition_sources": [],
                    "kernel_sources": [],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        run(["kaggle", "kernels", "push", "-p", str(kernel_dir)], env=env)

        record_status("pushed")
        print(f"[kaggle] Đã push kernel {user}/{slug} (account #{idx}: {account_display}). Có thể tắt máy.")
        print(f"[kaggle] Link: https://www.kaggle.com/code/{user}/{slug}")
        print(f"[kaggle] Kernel sẽ tự upload lên Drive: {gdrive_dir}/{run_id}.tar.gz")
        print(f"[kaggle] Nhớ ghi vào: {SUMMARY}")
    except Exception as exc:
        if record_status is not None:
            try:
                record_status(f"failed: {str(exc)[:100]}")
            except Exception:
                pass
        raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
