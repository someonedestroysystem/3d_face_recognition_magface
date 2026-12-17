# Hướng dẫn sử dụng Kaggle CLI & tổng hợp tài liệu đã tạo

## 1. Kaggle CLI là gì?

Kaggle CLI (`kaggle`) là công cụ dòng lệnh chính thức để thao tác với Kaggle từ terminal: tải/đăng dataset, chạy notebook/script trên GPU Kaggle, lấy output, quản lý model. Thay vì thao tác trên web, CLI giúp tự động hóa và lặp lại quy trình huấn luyện.

## 2. Cài đặt & xác thực

```bash
pip install kaggle
kaggle --version
```

Lấy API token: Kaggle → **Settings/Account → API → Create New API Token** → tải `kaggle.json`.

```bash
mkdir -p ~/.kaggle
mv kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

Hoặc dùng biến môi trường:

```bash
export KAGGLE_USERNAME="<username>"
export KAGGLE_KEY="<api_key>"
```

Kiểm tra cấu hình:

```bash
kaggle config view
kaggle config set -n username -v <username>
```

## 3. Cây lệnh tổng quan

```text
kaggle
├── competitions   # cuộc thi: list, files, download, submit
├── datasets       # dataset: list, files, download, create, version, status
├── kernels        # notebook/script: list, pull, push, status, output, init
├── models         # model: list, get, init, push, version, files
└── config         # cấu hình CLI
```

Xem trợ giúp bất kỳ lệnh nào:

```bash
kaggle --help
kaggle datasets --help
kaggle kernels push --help
```

## 4. Thao tác với Dataset

```bash
# Tìm & xem file
kaggle datasets list -s "photometric"
kaggle datasets files <owner>/<dataset-slug>

# Tải về (--unzip để giải nén)
kaggle datasets download -d sullyvan2002/photometric-db-new -p ./data --unzip

# Tạo dataset mới từ thư mục (cần dataset-metadata.json)
cd kaggle_upload/fr-code
kaggle datasets init -p .          # sinh template dataset-metadata.json
# sửa id thành <username>/<slug>, title, licenses...
kaggle datasets create -p .

# Cập nhật phiên bản mới cho dataset đã có
kaggle datasets version -p . -m "update code"
kaggle datasets status <owner>/<dataset-slug>
```

Ví dụ `dataset-metadata.json` của project:

```json
{
  "title": "fr-code",
  "id": "YOUR_KAGGLE_USERNAME/fr-code",
  "licenses": [{"name": "CC0-1.0"}]
}
```

> Lưu ý: thay `YOUR_KAGGLE_USERNAME` bằng username Kaggle thật trước khi `create/version`.

## 5. Thao tác với Kernel (notebook/script)

Kernel là notebook hoặc script chạy trên máy Kaggle (có thể bật GPU).

```bash
# Lấy kernel về local
kaggle kernels pull <user>/<kernel-slug> -p ./experiments

# Khởi tạo metadata cho kernel mới
kaggle kernels init -p ./my_kernel

# Đẩy kernel lên và chạy
kaggle kernels push -p ./my_kernel

# Theo dõi trạng thái (queued / running / complete / error)
kaggle kernels status <user>/<kernel-slug>

# Liệt kê kernel của mình
kaggle kernels list --user <username> --sort-by dateRun

# Tải output (log, checkpoint, file kết quả)
kaggle kernels output <user>/<kernel-slug> -p ./out
```

Ví dụ `kernel-metadata.json`:

```json
{
  "id": "YOUR_KAGGLE_USERNAME/single-albedo-iresnet18",
  "title": "single-albedo-iresnet18",
  "code_file": "single-albedo-iresnet18.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "dataset_sources": ["sullyvan2002/photometric-db-new"],
  "kernel_sources": [],
  "competition_sources": []
}
```

Các trường quan trọng:
- `code_file`: tên file notebook/script nằm cùng thư mục.
- `kernel_type`: `notebook` hoặc `script`.
- `enable_gpu`: bật GPU (mặc định tắt).
- `enable_internet`: bật Internet (mặc định tắt — cần bật nếu `pip install`).
- `dataset_sources`: gắn dataset (dataset đã mount vào `/kaggle/input/<ten-dataset>`).
- `is_private`: `true` để chỉ mình xem.

## 6. Thao tác với Model (Kaggle Models)

```bash
kaggle models list -s <query>
kaggle models get <owner>/<model-slug>
kaggle models init -p ./model_dir
kaggle models create -p ./model_dir
kaggle models version -p ./model_dir -m "v2"
```

## 7. Quy trình thực tế dùng trong project này

1. **Chuẩn bị dữ liệu**: upload `Photometric_DB_New` (train_set.csv, test_set.csv, gallery_set.csv, probe_set.csv, ảnh albedo/normalmap/depth) lên Kaggle dưới dạng dataset (`sullyvan2002/photometric-db-new`).
2. **Đóng gói code**: đưa `going_modular/` vào dataset `fr-code` (xem `kaggle_upload/fr-code/`), sau đó `datasets version` mỗi khi sửa code.
3. **Chạy thực nghiệm**: một notebook cho mỗi cấu hình (albedo/normalmap × iResNet18/ConvNeXtV2) trong `experiments/release_minh/...`; notebook clone/download code, trỏ `dataset_dir` vào `/kaggle/input/datasets/...`, bật GPU và chạy `fit(...)`.
4. **Theo dõi**: `kaggle kernels status <user>/<slug>`; xem log trên Kaggle UI hoặc `kaggle kernels output`.
5. **Thu checkpoint**: tải output về, lưu dạng dataset `kaggle_upload/face-ckpt-iresnet18/` (ví dụ `albedo_iresnet18_last_model.pth`, `normalmap_iresnet18_last_model.pth`).
6. **Phân tích**: đọc TensorBoard log (`logs/`) bằng `EventAccumulator` để lấy Centroid margin, d-prime, Fisher ratio, EER, AUROC, TAR@FAR, Rank-k, mAP, DIR@FAR; kết quả tổng hợp trong `readme.md`.

Luồng tóm tắt:

```text
local code/data
   │  kaggle datasets create/version
   ▼
Kaggle Dataset ──► Kaggle Kernel (GPU) ──► output/ (logs, .pth)
                                              │  kaggle kernels output
                                              ▼
                                    local phân tích & báo cáo
```

## 8. Lưu ý & lỗi thường gặp

- **Chưa xác thực**: thiếu `~/.kaggle/kaggle.json` → lỗi 401/403.
- **Quên bật GPU/Internet** trong `kernel-metadata.json` → chạy CPU hoặc lỗi `pip install`.
- **Dataset version**: sau khi `version`, kernel dùng dataset phải cập nhật/khởi động lại mới thấy bản mới.
- **`dataset-metadata.json` sai `id`**: phải đúng `<username>/<slug>`; lần đầu dùng `create`, các lần sau dùng `version`.
- **Quota**: GPU Kaggle giới hạn ~30 giờ/tuần; nên dùng `kernel_sources` hoặc lưu checkpoint qua dataset để tránh mất khi hết session.
- **Đường dẫn dataset**: trên Kaggle là `/kaggle/input/<slug>` (hoặc `/kaggle/input/datasets/<user>/<slug>`), khác với `Photometric_DB_New` ở local.
- **Không upload secret** (API token, đường dẫn cá nhân) vào dataset/kernel công khai.

## 9. Tổng hợp các tài liệu đã tạo

| File | Vị trí | Nội dung chính |
|------|--------|----------------|
| `readme.md` | root | So sánh cải tiến so với project cũ của Minh: xử lý dataset, chia tập (kèm ghi chú data leak), metrics mới, cải tiến toán học (LOO, d-prime, Fisher, EVT, bootstrap CI), lý do thêm metrics (AUC bão hòa, code AUC sai, pose 2 bị lọc), kết quả 4 thực nghiệm single (epoch 159) |
| `metrics_explained.md` | `doc/ai_review/` | Giải nghĩa công thức, ý nghĩa, cách đọc từng metric: Centroid Margin LOO, d-prime, Fisher ratio, EER/AUROC/TAR@FAR+EVT, Rank-k/CMC/mAP/DIR@FAR, Attribute AUROC, Bootstrap CI |
| `aireview.md` | `doc/ai_review/` | Đánh giá AI về project, các điểm reviewer sẽ chất vấn (dataset nhỏ, AUC bão hòa, metric centroid, baseline/ablation, novelty) và hướng nâng cấp |
| `kaggle_cli_overview.md` | `doc/ai_review/` | File này: hướng dẫn tổng quan Kaggle CLI + quy trình sử dụng trong project + tổng hợp tài liệu đã tạo |

### Kết quả thực nghiệm tóm tắt (epoch 159)

| Chỉ số | Albedo + iResNet18 | Normalmap + iResNet18 | Albedo + ConvNeXtV2 | Normalmap + ConvNeXtV2 |
|--------|-------------------:|----------------------:|--------------------:|-----------------------:|
| EER (verification) | 0.0853 | 0.0803 | 0.0719 | 0.0894 |
| Verification AUROC | 0.9672 | 0.9801 | 0.9712 | 0.9744 |
| Rank-1 (open-set) | 0.7647 | 0.6765 | 0.7500 | 0.8088 |
| mAP (open-set) | 0.8328 | 0.7948 | 0.8167 | 0.8547 |

- Normalmap + ConvNeXtV2 dẫn đầu Rank-1 (0.8088) và mAP (0.8547).
- Albedo + ConvNeXtV2 có EER thấp nhất (0.0719).
- Normalmap + iResNet18 có Verification AUROC cao nhất (0.9801).
