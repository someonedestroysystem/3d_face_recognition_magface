# Kế hoạch tối ưu project (branch `feature/optimization`)

Mục tiêu trước mắt: hoàn thiện project (tái lập thực nghiệm, dễ chạy, ổn định đa môi trường) trước khi tập trung research đóng góp để viết paper.

---

## Cải thiện 0 — Đơn giản hóa chạy thực nghiệm, cấu hình và theo dõi run

### Trả lời câu hỏi: có nên chuyển khỏi notebook không?

**Có, nên làm — nhưng ở mức đơn giản.** Hiện tại mỗi thực nghiệm là một notebook khai báo `CONFIGURATION`, sau đó tự copy kết quả vào `experiments/`. Cách này gây lặp code, khó so sánh và dễ lẫn file. Chỉ cần:
- huấn luyện chạy bằng **1 lệnh Python** với file config;
- kết quả (log, model, TensorBoard) **lưu ở máy nơi chạy**, không đưa lên GitHub;
- một file metadata nhỏ cho biết run chạy ở đâu, đã download về chưa và thuộc dataset nào;
- không cần Docker, không cần CI/CD phức tạp.

### 0.1. Cấu trúc tối giản đề xuất

```text
configs/
  datasets/
    photometric_db_new.yaml      # mô tả dataset: tên, root, các file split
    # sau này thêm dataset khác: put_db.yaml, ...
  single_albedo_iresnet18.yaml   # config thực nghiệm, trỏ tới dataset ở trên
  single_normalmap_convnextv2.yaml
  ...
going_modular/
  train.py / cli.py              # entrypoint chạy 1 run
  config.py                      # đọc + kiểm tra config (YAML/dataclass)
  runs.py                        # quét run, ghi/cập nhật manifest
  ...
runs/                            # gitignored — nơi chứa log/model thực tế
  photometric_db_new/
    single_albedo_iresnet18_20261217-180000/
      config.yaml                # snapshot config đã chạy
      run.json                   # metadata nhỏ: origin, dataset, commit, downloaded
      logs/ (TensorBoard)
      checkpoints/
scripts/
  run_kaggle.py                  # (tuỳ chọn) push kernel + tải output cho 1 account
  run_ssh.sh                     # (tuỳ chọn) rsync + ssh cho server
runs_manifest.csv                # file nhỏ, CÓ thể commit: index các run
```

### 0.2. Config và hỗ trợ nhiều dataset về sau

- Tách config dataset khỏi config thực nghiệm:
  - `configs/datasets/<dataset>.yaml`: `name`, `root`, `splits` (train/test/probe/gallery), đường dẫn CSV/ảnh.
  - Config thực nghiệm tham chiếu `dataset: photometric_db_new`, có thể override tham số.
- Dataloader đọc đường dẫn từ config, không hardcode `Photometric_DB_New`; khi thêm dataset mới chỉ cần thêm 1 file YAML và chuẩn hoá CSV đầu vào (giữ cột `id`, `session`, nhãn; ảnh theo layout `root/id/session/...`).
- Mỗi run lưu trong `runs/<dataset_name>/<exp>_<timestamp>/`, nên log/model của các dataset nằm tách biệt.
- Config lưu kèm: `run.json` ghi `dataset`, `git_commit`, `config_hash`, `seed`, `host`, `started_at`, biến thể config. Nhờ vậy sau này nhiều dataset vẫn truy vết được.

### 0.3. Luồng chạy đơn giản

```bash
# Local (1 GPU)
python -m going_modular train --config configs/single_albedo_iresnet18.yaml

# Server SSH (chạy trên server, kết quả lưu tại server)
./scripts/run_ssh.sh host /path/project configs/single_albedo_iresnet18.yaml

# Kaggle (mỗi lần dùng 1 account; kết quả nằm ở kernel/output)
python scripts/run_kaggle.py --account acc1 --config configs/single_albedo_iresnet18.yaml
```

- `train.py` tự tạo thư mục run, lưu `config.yaml`, log, checkpoint **tại máy đang chạy** (local/server/Kaggle), ghi `run.json`.
- Chỉ cần **1 file metadata nhỏ** cho mỗi run (`run.json`) + 1 bảng tổng hợp `runs_manifest.csv`. Không upload log/model lên GitHub (đã ignore `runs/`, `**logs**`, `**.pth**`).

Nội dung tối thiểu của `run.json`:

```json
{
  "run_id": "single_albedo_iresnet18_20261217-180000",
  "dataset": "photometric_db_new",
  "experiment": "single_albedo_iresnet18",
  "git_commit": "c45749c",
  "seed": 42,
  "origin": {
    "kind": "kaggle",
    "account": "acc1",
    "kernel_slug": "acc1/single-albedo-iresnet18",
    "remote_path": "/kaggle/working/..."
  },
  "artifacts": {
    "downloaded": false,
    "downloaded_at": null,
    "local_path": null
  }
}
```

Và `runs_manifest.csv` (file nhỏ, có thể commit) có các cột:

```text
run_id,dataset,experiment,origin_kind,origin_detail,remote_ref,downloaded,downloaded_at,local_path
```

- **Quy trình download**: xem `runs_manifest.csv` biết run nằm ở đâu (`origin_kind=local/ssh/kaggle`, `origin_detail` là host/account, `remote_ref` là hash?/kernel slug/đường dẫn server) → tải output từ Kaggle (`kaggle kernels output ...`) hoặc `scp/rsync` từ server về `runs/<dataset>/<run_id>/` → chạy lệnh đánh dấu:
  ```bash
  python -m going_modular runs mark-downloaded <run_id> --local-path runs/...
  ```
  Lệnh này cập nhật `run.json` + `runs_manifest.csv` (`downloaded=true`, `downloaded_at`, `local_path`).
- `python -m going_modular runs sync` quét các `run.json` đã có trong `runs/` để dựng lại/cập nhật manifest, khỏi phải sửa tay CSV.
- Chạy nhiều account Kaggle: `run_kaggle.py --account <name>` đọc token riêng (ví dụ `~/.kaggle/accounts/<name>/kaggle.json`, không commit); ghi account + kernel slug vào `origin` để biết run thuộc account nào. Không cần scheduler/quota phức tạp lúc này.

### 0.4. CI/CD — giữ tối thiểu

- **Không cần Docker, không cần CD tự động.**
- (Tuỳ chọn) 1 workflow CI đơn giản chạy `pytest` smoke test + `ruff` khi push/PR nếu muốn; không tự động deploy hay train.
- Ưu tiên viết **smoke test nhỏ** chạy nhanh trên CPU (vài batch dữ liệu giả) để kiểm tra refactor không làm vỡ training/metrics; có thể chạy bằng tay trước khi push, chưa cần GitHub Actions.

**Tiêu chí hoàn thành**:
- Chạy 1 thực nghiệm bằng 1 lệnh từ config; không cần notebook.
- 4 thực nghiệm single tái lập được bằng config và cho kết quả tương đương bản trong `readme.md`.
- Log/model nằm ở `runs/` local (hoặc máy remote), không bị commit; `runs_manifest.csv` chỉ rõ origin và trạng thái download.
- Thêm dataset mới = thêm 1 file `configs/datasets/<name>.yaml`, không sửa code training.

---

## Cải thiện 1 — Chuyển task pose sang 6DRepNet (baseline trước)

### 1.1. Hiện trạng

- Dataset đã có cột liên tục `Pose_Roll`, `Pose_Pitch`, `Pose_Yaw` do 6DRepNet sinh sẵn trong `Photometric_DB_New/{train,test,probe,gallery}_set.csv` (từ `preprocess/4_Bad_pose.ipynb` và `preprocess/6_Multitask_Metadata.ipynb`).
- Model hiện tại (`PoseDetectModule`, `going_modular/model/head/pose.py`) chỉ là phân loại **2 lớp** (`out_neurons=2`) với nhãn `Pose` gốc; `MultiTaskLoss` dùng FocalLoss cho `pose` và `da_pose`.
- Vì vậy có thể làm task pose mới **không cần trích xuất lại ảnh**, chỉ cần sửa dataloader + head + loss.

### 1.2. Nguyên tắc thực nghiệm

1. **Khóa baseline trước**: cố định split, seed, backbone, lr, epochs, loss weights; tái lập baseline 2-class pose (có thể dùng chính 4 kết quả single trong `readme.md` làm baseline tham chiếu, nhưng nên chạy lại ít nhất 1–2 cấu hình qua pipeline CLI mới để công bằng).
2. Chỉ thay **một biến** (pose label + head + loss) giữa baseline và thí nghiệm mới; cùng seed/data.
3. Lưu checkpoint, metrics pose riêng và ID metrics để so sánh.

### 1.3. Thiết kế

- **Phương án chính — regression 3 góc**: `PoseDetectModule` đổi output thành 3 (yaw, pitch, roll), chuẩn hóa (ví dụ chia 90° hoặc dùng radian) để ổn định loss; dùng `SmoothL1Loss`/`Huber` (hoặc L1). `da_pose` cũng là regression với GRL. Có thể mask các giá trị pose ngoài ngưỡng nếu cần.
- **Phương án phụ — phân loại 6DRepNet theo bin**: rời rạc hóa yaw/pitch/roll thành các lớp (ví dụ frontal/trái/phải/lên/xuống hoặc bin ±10°, ±20°); giữ FocalLoss nếu muốn tái dùng head/loss hiện có. Dùng làm ablation.
- **Hướng nghiên cứu sau**: dùng pose như điều kiện (FiLM/feature modulation) hoặc disentanglement để cải thiện trực tiếp ID embedding; chưa làm trong bước này.

### 1.4. Các file sẽ sửa

- `going_modular/dataloader/multitask.py`: trả thêm tensor pose liên tục `[3]` (hoặc đổi nhãn `Pose` nếu chọn bin), giữ tương thích ngược bằng cờ `pose_mode`/`pose_source` trong config.
- `going_modular/model/head/pose.py`: `out_neurons=3` (hoặc số bin), giữ `pose_embedding`.
- `going_modular/loss/MultiTaskLoss.py`: thêm nhánh regression/Bin loss cho `pose` và `da_pose`, giữ trọng số `loss_pose_weight`, `loss_da_pose_weight`.
- `going_modular/metrics/`: thêm metric cho pose: MAE theo từng trục (yaw/pitch/roll, độ), MAE tổng, correlation/Pearson, tỉ lệ sai số trong ±5°/±10°; nếu dùng bin thì macro-F1/balanced accuracy.
- `going_modular/metrics/roc_auc.py` và `train.py`: bỏ/sửa metric AUC cho pose nếu pose thành regression (AUC không còn phù hợp); tránh hardcode/lỗi thiếu lớp như đã ghi trong `readme.md`.

### 1.5. Bộ thực nghiệm và tiêu chí

- **B0**: baseline 2-class pose (hiện tại) — 4 cấu hình single hoặc tối thiểu 1 cặp đại diện (albedo+iresnet18, normalmap+convnextv2).
- **E1**: 6DRepNet regression 3 góc.
- **E2 (tùy chọn)**: 6DRepNet binned classification.
- So sánh: pose MAE/F1 + ID metrics (Centroid margin, d-prime, Fisher, EER, AUROC, TAR@FAR, Rank-1, mAP, DIR@FAR) với bootstrap CI; kiểm tra không rò rỉ dữ liệu (6DRepNet label sinh offline, cùng split, không dùng test để train).
- Chấp nhận E1 nếu ID metrics không giảm đáng kể (trong khoảng CI) và pose MAE tốt hơn baseline ở các ngưỡng sai số.

---

## Cải thiện 2 — Đa GPU, GPU không đồng nhất và lớp FC của MagFace

### 2.1. Hiện trạng và vấn đề

- `train.py`/`concat_train.py` đang single-device: `model.to(device)`, vòng lặp `train_epoch`/`test_epoch` thủ công, `ModelCheckpoint` lưu `model.state_dict()` trực tiếp, metrics tính lại toàn bộ train/test mỗi epoch.
- Cần chạy được: 1 GPU local, 2 GPU trên Kaggle, 2×1080Ti trên server, và các GPU khác nhau về VRAM/khả năng (1080Ti 11GB không có tensor cores; T4/P100 16GB; A100...).

### 2.2. Chiến lược đa GPU

1. **Chọn strategy qua config**: `strategy: auto | single | dp | ddp`.
   - `single` mặc định cho dataset nhỏ (2634 ảnh train): nhanh, ít phức tạp, dễ tái lập.
   - `ddp` ưu tiên khi cần 2 GPU (Kaggle/server): `torchrun --nproc_per_node=N`; `DistributedSampler(..., drop_last=True)`; `DistributedDataParallel(model, device_ids=[local_rank])`.
   - `dp` (`DataParallel`) chỉ để thử nhanh; ít hiệu quả hơn và cần lưu ý SyncBatchNorm.
2. **Đồng bộ dữ liệu và bước tối ưu**: `drop_last=True` (hoặc `torch.distributed.algorithms.join`) để mọi rank có cùng số batch/epoch, tránh treo do lệch số bước; batch/rank = global batch / world_size; seed rank-aware; chỉ rank 0 ghi checkpoint/log/TensorBoard; eval/checkpoint cần `barrier()`.
3. **BatchNorm**: khi batch/rank nhỏ (<8–16), BN stats lệch → dùng `torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)` (chọn được qua config) hoặc tăng batch/accumulate; với ảnh 112×112 và 2 GPU nên thử SyncBN.
4. **Metrics đa GPU**: hoặc chỉ đánh giá trên rank 0 với dataloader test, hoặc `all_gather_object` embedding từ các rank rồi tính một lần; tránh mỗi rank tự tính/lưu trùng.
5. **GPU không đồng nhất**:
   - Batch/GPU phải vừa VRAM nhỏ nhất (1080Ti 11GB): đặt `per_gpu_batch` thấp, dùng gradient accumulation để giữ effective batch; **không** đặt số bước khác nhau giữa các rank trong DDP.
   - Mixed precision: chỉ bật AMP khi compute capability ≥ 7.0 (T4/V100/A100); 1080Ti (Pascal) nên FP32 hoặc test kỹ FP16; cấu hình `amp: true/false` tự nhận theo GPU.
   - Không buộc mọi môi trường dùng cùng số GPU; kết quả so sánh bằng effective batch + cùng seed (lưu ý seed khác nhau có thể gây chênh lệch nhỏ; báo cáo trung bình nhiều seed khi so sánh).
6. **Lưu ý thực tế**: với 2634 ảnh và 159 epoch, overhead DDP có thể làm chậm hơn 1 GPU nếu bottleneck là I/O EXR. Nên benchmark 1 GPU vs 2 GPU trước khi mặc định DDP; nếu không nhanh hơn, giữ single GPU + tối ưu dataloader.

### 2.3. Lớp FC cuối của MagFace (`MagLinear`) khi huấn luyện song song

- `MagLinear.weight` có shape `[512, num_classes]` — mỗi cột là vector tâm (prototype) của một class; với 351–363 class chỉ ~0.18M tham số.
- **DDP**: mỗi GPU giữ một bản sao đầy đủ của `weight`. Mỗi rank tính loss trên batch cục bộ (tất cả class đều tham gia vào softmax/cross-entropy), gradient của `weight` được DDP **all-reduce trung bình** trước `optimizer.step()`. Vì mọi rank khởi tạo giống nhau và nhận cùng gradient tổng hợp, các bản sao `weight` (tâm class) luôn đồng bộ; tương đương mặt toán học với cập nhật trên global batch (khi batch/rank bằng nhau). Không cần shard tâm class theo GPU.
- **DataParallel**: mỗi forward replicate module; gradient cũng được reduce; nhưng hiệu năng kém và BN cần chú ý — không khuyến nghị làm mặc định.
- **Không chia lớp theo GPU** (model parallel) vì `num_classes` nhỏ; nếu tương lai num_classes rất lớn mới cân nhắc PartialFC/sampled softmax.
- `WeightClassMagLoss.alpha` phải nằm trên đúng device của target; checkpoint unwrap `model.module.state_dict()` khi lưu; khi resume load state dict vào model trước khi wrap DDP.

### 2.4. Có nên cải thiện lớp FC cuối để huấn luyện nhanh hơn?

**Không cần thiết ở quy mô hiện tại.** Chi phí `512 × num_classes` matmul (batch 64 × 512 × ~360) rất nhỏ so với backbone và đọc ảnh EXR; tối ưu FC gần như không cải thiện thời gian. Chỉ nên thay khi `num_classes` rất lớn (hàng chục nghìn) hoặc VRAM bị chiếm chủ yếu bởi FC.

**Bottleneck thực tế cần tối ưu**:
1. **Đọc EXR**: decode EXR mỗi epoch tốn CPU; cân nhắc tiền xử lý sang `.npy`/`.pt` (float16/float32) hoặc cache, thêm `persistent_workers=True`, `prefetch_factor`, `pin_memory=True`, đủ `num_workers` (nhưng không quá nhiều gây tranh CPU).
2. **Tính metrics mỗi epoch**: `train.py` đang chạy `compute_auc` trên train + `gather_data` test + `compute_centroid_metrics` (gồm pairwise N×N) mỗi epoch → có thể chiếm thời gian đáng kể; nên tính đầy đủ mỗi K epoch (ví dụ 5), còn lại log loss nhanh; hoặc tận dụng embedding đã forward; chunked pairwise cho tập lớn.
3. **AMP + channels_last + `torch.compile`** (nếu torch hỗ trợ) cho backbone; kiểm tra tương thích 1080Ti.
4. **Early stopping / checkpoint**: giữ nguyên cho đến khi hết quota để tránh mất tiến độ; checkpoint nên lưu đủ state để resume (đã có `ModelCheckpoint`).

### 2.5. Tiêu chí hoàn thành

- `strategy=single` chạy 1 GPU local; `strategy=ddp` chạy 2 GPU Kaggle và 2×1080Ti (hoặc ít nhất 2 GPU khác nhau) với cùng config, cùng effective batch.
- Không deadlock, không lệch device khi resume; checkpoint từ DDP load được ở single GPU.
- Metrics/ID ở 1 GPU vs 2 GPU khác nhau trong sai số chấp nhận được (report rõ seed/effective batch); benchmark cho thấy cải thiện hoặc quyết định giữ single GPU có căn cứ.
- Tài liệu hoá cấu hình GPU trong `readme`/`doc/ai_review`.

---

## Thứ tự thực hiện đề xuất

1. **Cải thiện 0**: config dataset + config thực nghiệm + CLI tối giản + run metadata/manifest; tái lập baseline 4 thực nghiệm (nền cho mọi thứ).
2. **Cải thiện 2**: multi-GPU + hiệu năng (làm sau khi pipeline CLI ổn định; cũng giúp chạy baseline nhanh hơn).
3. **Cải thiện 1**: baseline pose 2-class (khóa kết quả) → 6DRepNet regression (và ablation binned) → so sánh ID + pose metrics.

Mỗi bước nên có commit nhỏ, kết quả ghi vào `runs/` (local/remote), cập nhật `runs_manifest.csv` và bảng trong `readme.md`.
