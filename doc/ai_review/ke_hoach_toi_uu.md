# Kế hoạch tối ưu project (branch `feature/optimization`)

Mục tiêu trước mắt: hoàn thiện project (tái lập thực nghiệm, dễ chạy, ổn định đa môi trường) trước khi tập trung research đóng góp để viết paper.

---

## Cải thiện 0 — Chạy thực nghiệm bằng script, lưu run theo dataset, tự động hóa Kaggle/VM

### Nguyên tắc

- **Không thay đổi logic trong `going_modular/` hiện tại.** Mọi thứ mới nằm ngoài: `scripts/`, `configs/`, workflow GitHub Actions. Các wrapper chỉ import và gọi lại `going_modular` y như notebook, giữ nguyên hành vi huấn luyện/metrics.
- Mỗi run ~0.5 GB nên **không commit log/model lên GitHub**; chỉ giữ file metadata nhỏ trong repo.
- Cấu trúc đơn giản, ưu tiên tự động phần cần thiết; không thêm Docker hay hệ thống CI/CD phức tạp.
- Mỗi dataset có thể cần dataloader riêng — **không ép chung một interface**. Chỉ cần thống nhất vị trí `configs/<dataset>/` và `runs/<dataset>/`.

### 0.1. Cấu trúc thư mục

```text
configs/
  photometric_db_new/
    single_albedo_iresnet18.yaml
    single_normalmap_iresnet18.yaml
    single_albedo_convnextv2.yaml
    single_normalmap_convnextv2.yaml
  dataset_khac/
    exp_01.yaml
runs/                                  # gitignored
  photometric_db_new/
    single_albedo_iresnet18_20261217-180000/
      config.yaml                      # snapshot config đã chạy
      run.json                         # metadata nhỏ: origin, dataset, Drive link, trạng thái
      logs/                            # TensorBoard
      checkpoints/
  dataset_khac/
    ...
scripts/
  train_from_config.py                 # đọc YAML, dựng lại đúng các bước trong notebook rồi gọi going_modular
  upload_drive.py                      # nén run + upload Google Drive (dùng rclone/Drive API)
  vm_run.sh                            # chạy trên VM, upload Drive, xóa run khỏi VM
  kaggle_run.py                        # (hoặc dùng trực tiếp kaggle CLI trong workflow) push kernel, chờ, tải output
.github/workflows/
  kaggle_on_dev.yml                    # trigger khi có merge request vào nhánh dev
runs_manifest.csv                      # file nhỏ, có thể commit: index toàn bộ run
```

### 0.2. Config: gắn với dataset, cho phép dataloader riêng

- Config experiment đặt trong `configs/<dataset>/<experiment>.yaml`; tự khai báo:
  ```yaml
  dataset: photometric_db_new
  dataset_dir: Photometric_DB_New
  dataset_loader: scripts.loaders.photometric_db_new:create_dataloaders
  data_type: albedo
  backbone: miresnet18
  epochs: 159
  batch_size: 64
  base_lr: 1e-4
  loss_weights: {...}
  seed: 42
  ```
- `dataset_loader` là `module:function` (hoặc class) do từng dataset tự cung cấp; hàm này trả về `train_dataloader, test_dataloader, probe_dataloader, gallery_dataloader` đúng như code hiện tại đang dùng. Dataset mới chỉ cần thêm loader riêng (nếu cần) + file YAML, không sửa dataset khác.
- Không bắt buộc mọi dataset chung một cấu trúc CSV/ảnh; chỉ cần loader trả về đúng dữ liệu cho `fit(...)`.
- `runs/` có thư mục con theo dataset: `runs/<dataset>/<experiment>_<timestamp>/`.
- `train_from_config.py`:
  1. đọc YAML, kiểm tra field bắt buộc;
  2. gọi `dataset_loader` + khởi tạo model/loss/optimizer/scheduler/checkpoint đúng như notebook hiện tại;
  3. gọi `going_modular.train_eval.train.fit` không sửa code bên trong;
  4. ghi `run.json`, snapshot `config.yaml`, log/checkpoint vào thư mục run.
- Không cần refactor `going_modular`; nếu sau này thêm pose 6DRepNet / multi-GPU (Cải thiện 1, 2) mới sửa trực tiếp phần liên quan.

### 0.3. Metadata run và manifest

`run.json` (nhỏ, luôn nằm trong thư mục run và có thể gửi kèm khi sync):

```json
{
  "run_id": "single_albedo_iresnet18_20261217-180000",
  "dataset": "photometric_db_new",
  "experiment": "single_albedo_iresnet18",
  "git_commit": "c45749c",
  "seed": 42,
  "origin": {
    "kind": "local | vm | kaggle | github_actions",
    "host_or_account": "may-ca-nhan | user@vm | acc1 | gha-run-123",
    "ref": "đường dẫn server | kaggle kernel slug | workflow run URL"
  },
  "storage": {
    "type": "local | google_drive",
    "drive_path": "runs/photometric_db_new/single_albedo_iresnet18_20261217-180000.tar.gz",
    "drive_link": "...",
    "uploaded": true,
    "uploaded_at": "2026-12-17T18:00:00+07:00"
  },
  "artifacts": {
    "downloaded": false,
    "downloaded_at": null,
    "local_path": null
  }
}
```

`runs_manifest.csv` — 1 dòng/run, dùng để biết run ở đâu, đã upload/download chưa (có thể commit vì rất nhỏ):

```text
run_id,dataset,experiment,origin_kind,origin_detail,remote_ref,storage_type,drive_path,uploaded,downloaded,downloaded_at,local_path
```

- `python scripts/runs.py sync`: quét các `run.json` trong `runs/` để cập nhật manifest.
- `python scripts/runs.py mark-downloaded <run_id> --local-path ...`: đánh dấu đã tải từ Drive/remote về máy.
- Với run local: `storage.type=local`, `uploaded=false`, không cần Drive.

### 0.4. Ba môi trường chạy

**Local (máy bạn)** — lưu run tại máy, không upload Drive:

```bash
python scripts/train_from_config.py --config configs/photometric_db_new/single_albedo_iresnet18.yaml
```

- Kết quả nằm ở `runs/<dataset>/<run_id>/`; `run.json` ghi `origin.kind=local`, `storage.type=local`.

**VM/server dùng chung** — train xong upload Drive rồi xóa sạch khỏi VM:

```bash
./scripts/vm_run.sh <vm_host> configs/photometric_db_new/single_albedo_iresnet18.yaml
```

1. Sync/clone code + config lên VM, dùng thư mục làm việc riêng (ví dụ `/scratch/$USER/<run_id>/`).
2. Chạy `train_from_config.py`; log/checkpoint nằm trong workdir.
3. Khi train xong thành công: nén run (ví dụ `tar -czf <run_id>.tar.gz` hoặc `zstd`), upload lên Google Drive đúng cây `runs/<dataset>/<run_id>/` bằng `scripts/upload_drive.py` (rclone/Drive API, credentials để ngoài repo, `chmod 600`).
4. Kiểm tra upload thành công → ghi `run.json` (`storage.type=google_drive`, `drive_path`, `uploaded=true`) → **xóa toàn bộ workdir/run khỏi VM** (`rm -rf ...`) và các file tạm để tránh chiếm dung lượng chung.
5. Nếu upload thất bại: giữ lại workdir trên VM để retry, thoát với lỗi rõ ràng. Không xóa trước khi xác nhận upload.
6. Ghi/cập nhật `runs_manifest.csv` để lần sau biết run nằm trên Drive; muốn tải về thì tải theo `drive_path` và đánh dấu `downloaded=true`.

**Kaggle qua GitHub Actions** — mỗi merge request vào `dev` tự chạy:

- Workflow `.github/workflows/kaggle_on_dev.yml`:
  - trigger: `pull_request` nhắm vào nhánh `dev` (có thể thêm `push` sau merge nếu muốn);
  - checkout repo, cài Python + `kaggle` CLI (dùng cache nếu tiện);
  - xác thực Kaggle bằng GitHub Secrets theo account (ví dụ `KAGGLE_USERNAME_ACC1`, `KAGGLE_KEY_ACC1`; mỗi account 1 bộ secret, không commit token);
  - đọc config experiment (mặc định 1 config trong PR hoặc danh sách cấu hình trong workflow), sinh `kernel-metadata.json` và push kernel lên Kaggle; kernel chạy `scripts/train_from_config.py` với dataset source có sẵn;
  - poll `kaggle kernels status` đến khi xong (có timeout);
  - tải output bằng `kaggle kernels output` (log/checkpoint/`run.json`);
  - upload archive run lên Google Drive bằng service account (secret `GDRIVE_SERVICE_ACCOUNT_JSON` + `GDRIVE_FOLDER_ID`; rclone hoặc Google Drive API) vào `runs/<dataset>/<run_id>/`;
  - cập nhật `runs_manifest.csv` (origin `github_actions`, account Kaggle, workflow run URL, drive path) và lưu nhỏ `run.json`/manifest làm artifact/commit nếu cần;
  - không upload log/model lên GitHub (chỉ nằm trên Kaggle output/Drive).
- Multiple Kaggle accounts về sau: thêm bộ secret cho từng account và chọn account bằng input/matrix; `run.json` ghi rõ account đã dùng.
- Giới hạn thực tế: runner GitHub free có timeout; nếu train dài, cân nhắc chỉ submit + poll trong giới hạn hoặc chuyển bước tải/upload sang workflow `schedule`/job riêng (giữ đơn giản trước).

### 0.5. Tiêu chí hoàn thành cải thiện 0

- Chạy 1 thực nghiệm bằng 1 lệnh từ YAML (`scripts/train_from_config.py`), không cần notebook; `going_modular/` không bị đổi logic.
- 4 thực nghiệm single tái lập được từ config, kết quả nằm đúng `runs/photometric_db_new/...`, tương đương bản trong `readme.md`.
- Thêm dataset mới: tạo `configs/<dataset>/` + loader riêng (nếu cần) + `runs/<dataset>/`; không ảnh hưởng dataset cũ.
- Local: run ở local, không lên Drive. VM: upload Drive thành công rồi xóa sạch workdir trên VM. Kaggle: PR vào `dev` tự chạy và upload Drive.
- `runs_manifest.csv` cho biết location, Drive path, trạng thái upload/download của từng run.
- Không có log/model 0.5 GB nào bị commit lên GitHub.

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

1. **Cải thiện 0**: script chạy từ config + `runs/<dataset>/` + metadata/manifest + upload Drive cho VM/Kaggle; tái lập baseline 4 thực nghiệm (nền cho mọi thứ, không đổi logic `going_modular`).
2. **Cải thiện 2**: multi-GPU + hiệu năng (làm sau khi pipeline CLI ổn định; cũng giúp chạy baseline nhanh hơn).
3. **Cải thiện 1**: baseline pose 2-class (khóa kết quả) → 6DRepNet regression (và ablation binned) → so sánh ID + pose metrics.
