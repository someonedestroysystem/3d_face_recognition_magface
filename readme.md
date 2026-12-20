# Báo cáo cải tiến so với project cũ của Minh (FR_Photometric_Stereo)

Nguồn tham khảo: [minh4923/FR_Photometric_Stereo/tree/convnext-v2-dev](https://github.com/minh4923/FR_Photometric_Stereo/tree/convnext-v2-dev)

## 1. Xử lý dataset

| Mục             | Cách của Minh                                                                                                                                                                                                                                                                                                                                                                       | Cách cải thiện                                                                                                 |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| Mediapipe        | Phiên bản cũ, mô hình nhúng trong thư viện; lib ngừng hỗ trợ từ 1/3/2023 và đã bị xóa khỏi gói pip                                                                                                                                                                                                                                                                 | Chuyển đổi code sang sử dụng thư viện mới và tải file model về, detect được nhiều khuôn mặt hơn |
| Mốc khuôn mặt | Thêm 10 điểm tròng mắt (iris) và 52 chỉ số biểu cảm (nháy mắt, nhếch mép, nh artificially nhấy mày...)                                                                                                                                                                                                                                                                | Giữ lại; mediapipe mới detect nhiều khuôn mặt hơn giúp mốc ổn định hơn                               |
| Crop             | Bounding box mediapipe, mở rộng tối đa thành ô vuông; khi mặt gần biên không thể mở rộng ô vuông → resize làm thay đổi tỷ lệ khuôn mặt                                                                                                                                                                                                                        | Thêm padding để được ô vuông trước khi resize; dùng landmark vùng mũi làm tâm bbox để mở rộng  |
| Detect Pose      | SolvePnP: độ tin cậy hạn chế (landmark 2D ghép với bộ điểm mặt 3D cố định, tiêu cự f = width cố định → sai lệch pose); label . Mục đích loại bỏ các pose quá lớn trong quá trình xử lý. <br />Tuy nhiên sau khi loại bỏ lại sử dụng task pose gốc của dataset. Task pose này chất lượng không tốt nên huấn luyện task không tốt. | Thay bằng 6DRepNet, pose chính xác hơn; dùng label 6DRepNet thay label pose gốc trong nhận diện id        |

## 2. Cách chia tập dữ liệu

- Đã lọc `Pose == 2` trước khi chia split để khớp pose head 2 lớp hiện tại.
- Tách tập đánh giá theo ID thành 3 tập độc lập (không trùng ID):

| Tập                                     | Mẫu | IDs |
| ---------------------------------------- | ---: | --: |
| Train (`train_set.csv`)                | 2072 | 280 |
| Validation (`val_set.csv`)             |  562 |  71 |
| Test (`test_set.csv`, gallery + probe) |  136 |  68 |

- Test gồm **68 gallery** (1 ảnh/ID) + **68 probe** (1 ảnh/ID), ưu tiên khác session và `Emotion == 0`. `test_set.csv` có cột `subset` (`gallery`/`probe`) nên pipeline hiện tại không cần tách thêm `probe_set.csv`/`gallery_set.csv`.
- **Đã khắc phục data leak:** `val_set` chỉ dùng để chọn checkpoint tốt nhất theo `verification_auc`; `test_set` chỉ dùng để đánh giá cuối cùng, không dùng cho early stopping hay chọn model.

## 3. Cách huấn luyện & metrics mới

Ở code đồ án cũ và code của Minh, metrics AUC và accuracy không đủ để so sánh xem mô hình đã được huấn luyện tốt hay chưa. Hai metrics này rất dễ bão hòa khi mô hình đã học đủ tốt để phân loại các lớp. Thực tế lúc này mô hình còn có thể huấn luyện tốt hơn nữa: các embedding của các lớp còn có thể cách xa nhau hơn, và các embedding trong cùng một lớp có thể được huấn luyện sao cho chúng biểu diễn tốt hơn nữa. Vì vậy tôi bổ sung thêm các metrics sau để việc đánh giá trở nên rõ ràng hơn.

### 3.1 Centroid Margin (LOO)

$$
m_i = \hat{\mathbf{x}}_i^\top \mathbf{w}_{c}^{-i}
      - \max_{c' \neq c} \hat{\mathbf{x}}_i^\top \mathbf{w}_{c'},
\qquad
\text{Centroid Margin} = \frac{1}{N}\sum_i m_i
$$

Minh tính centroid **bao gồm chính mẫu đang xét** → điểm số tự so sánh $s^+$ bị thổi phồng, đặc biệt với gallery 1 ảnh/ID. Tôi tính centroid leave-one-out $\mathbf{w}_c^{-i}$ (bỏ chính mẫu $i$) để tránh thổi phồng điểm số tự so sánh. Metric này đo biên an toàn trung bình giữa ID của mẫu và ID gần nhất.

### 3.2 d-prime (thay cho `centroid_j`)

$$
d' = \frac{\mu_{\text{same}} - \mu_{\text{diff}}}{\sqrt{\tfrac{1}{2}\left(\sigma_{\text{same}}^2 + \sigma_{\text{diff}}^2\right)}}
$$

Minh dùng `centroid_j = mean(m)/std(m)`, có thể bị "game": cộng hằng số vào mọi margin thì mean tăng, std không đổi → chỉ số tăng dù phân tách không tốt hơn; khi $\text{std} \to 0$ thì chỉ số tiến tới vô cùng. Tôi dùng d-prime trên phân bố cặp same/different ID, dựa trên signal detection theory và không bị ảnh hưởng bởi phép dịch hằng số.

Công thức trên là d-prime **có dấu** theo định nghĩa chuẩn (không lấy trị tuyệt đối), nên về lý thuyết có thể âm nếu $\mu_{\text{same}} < \mu_{\text{diff}}$ (mô hình kém/đảo chiều phân tách). Trong code (`centroid_metrics.py`) cũng tính đúng như vậy. Kiểm tra logs của cả 4 thực nghiệm cho thấy d-prime luôn dương ở mọi epoch (giá trị nhỏ nhất ~0.756), nên thực tế không có trường hợp âm. Nếu muốn dùng như một khoảng cách độ lớn thì có thể lấy $|d'|$, nhưng giữ dấu sẽ giữ được thông tin phân tách bị đảo chiều.

### 3.3 Fisher ratio (LDA)

$$
J = \frac{\operatorname{tr}(S_b)}{\operatorname{tr}(S_w)}
$$

Tỉ số scatter between-class / within-class (LDA); lớn hơn nghĩa là cụm các ID tách biệt và chặt chẽ hơn.

### 3.4 Verification + EVT

Tôi bổ sung EER, AUROC trên các cặp same/different ID và TAR@FAR tại FAR = 1e-2, 1e-3, 1e-4. Với FAR thấp, mẫu impostor quá ít để ước lượng ngưỡng empirical, nên tôi fit Generalized Pareto Distribution (GPD) cho đuôi trên của phân bố impostor scores rồi ngoại suy ngưỡng.

### 3.5 Bootstrap CI theo cluster identity

Tất cả metric có CI 95% bằng cluster bootstrap trên identity (`n_boot=1000` khi đánh giá cuối). Với 68 ID, CI là bắt buộc để tránh kết luận từ nhiễu.

### 3.6 Open-set trên probe/gallery

Đánh giá open-set gồm Rank-1/5/10, CMC, mAP, EER, AUROC, TAR@FAR và DIR@FAR. Gallery được gộp thành 1 template/ID (mean embedding + L2 normalize), probe giữ từng ảnh. Attribute AUROC được tính đúng one-vs-rest (macro).

### 3.7 Lỗi tính AUC ở code gốc

Trong code ban đầu của Minh, cách tính AUC chỉ đúng cho task id; các task thuộc tính còn lại (pose, emotion, gender, facial hair, spectacles) lại tính theo kiểu "correctness vs confidence" thay vì AUROC one-vs-rest chuẩn. Do đó AUC của các task này tăng lên 1 rất nhanh trong quá trình huấn luyện nhưng không phản ánh đúng chất lượng mô hình. Tôi đã sửa lại để tính AUROC one-vs-rest (macro) đúng cho từng lớp và xử lý trường hợp tập test thiếu lớp để tránh lỗi/nan.

## 4. Kết quả thí nghiệm

> **Lưu ý:** bảng kết quả dưới đây là baseline cũ (159 epoch, `batch_size=64`, trước khi tách validation và trước tối ưu multi-GPU) để so sánh lịch sử. Baseline single-GPU 99 epoch sau khi tách val nằm trong `doc/ai_review/bao_cao_ket_qua.md`; kết quả multi-GPU hiện tại ở mục 6.

Huấn luyện trên `Photometric_DB_New`, backbone MTLFaceRecognition, MagFace loss, image_size=112, batch_size=64, 159 epoch. Đánh giá trên test_set (68 ID, 136 mẫu: gallery 68 + probe 68), n_boot=1000.

| Chỉ số                  | Albedo + iResNet18 | Normalmap + iResNet18 | Albedo + ConvNeXtV2 | Normalmap + ConvNeXtV2 |
| ------------------------- | -----------------: | --------------------: | ------------------: | ---------------------: |
| Loss/train                |             2.3118 |                2.4305 |              1.0680 |                 1.0211 |
| Centroid margin           |             0.1620 |                0.1324 |              0.1803 |                 0.1947 |
| Centroid margin CI 95%    |   [0.2778, 0.3735] |      [0.2514, 0.3426] |    [0.3187, 0.4243] |       [0.3225, 0.4211] |
| d-prime                   |             2.7519 |                2.7855 |              2.7548 |                 2.9053 |
| d-prime CI 95%            |   [2.4469, 3.9621] |      [2.5306, 3.6981] |    [2.3836, 3.8191] |       [2.5314, 4.0747] |
| Fisher ratio              |             3.4463 |                3.2101 |              3.0459 |                 3.4228 |
| Fisher ratio CI 95%       |   [2.8805, 4.0359] |      [2.7339, 3.7259] |    [2.5829, 3.5404] |       [2.8940, 4.0034] |
| EER (verification)        |             0.0853 |                0.0803 |              0.0719 |                 0.0894 |
| EER CI 95%                |   [0.0328, 0.1281] |      [0.0317, 0.1318] |    [0.0271, 0.1251] |       [0.0272, 0.1227] |
| Verification AUROC        |             0.9672 |                0.9801 |              0.9712 |                 0.9744 |
| Verification AUROC CI 95% |   [0.9460, 0.9935] |      [0.9736, 0.9950] |    [0.9476, 0.9953] |       [0.9552, 0.9952] |
| TAR@FAR=1e-2              |             0.7353 |                0.7353 |              0.7500 |                 0.7500 |
| TAR@FAR=1e-3              |             0.6176 |                0.5147 |              0.5882 |                 0.6324 |
| TAR@FAR=1e-4              |             0.4559 |                0.4412 |              0.4559 |                 0.4412 |

**Open-set (probe/gallery):**

| Chỉ số           | Albedo + iResNet18 | Normalmap + iResNet18 | Albedo + ConvNeXtV2 | Normalmap + ConvNeXtV2 |
| ------------------ | -----------------: | --------------------: | ------------------: | ---------------------: |
| Rank-1             |             0.7647 |                0.6765 |              0.7500 |                 0.8088 |
| Rank-5             |             0.9265 |                0.9412 |              0.9118 |                 0.8971 |
| Rank-10            |             0.9559 |                0.9706 |              0.9412 |                 0.9118 |
| mAP                |             0.8328 |                0.7948 |              0.8167 |                 0.8547 |
| EER                |             0.0847 |                0.0808 |              0.0725 |                 0.0890 |
| Verification AUROC |             0.9671 |                0.9802 |              0.9710 |                 0.9742 |
| DIR@FAR=1e-2       |             0.7206 |                0.6618 |              0.7206 |                 0.7353 |
| DIR@FAR=1e-3       |             0.6029 |                0.5294 |              0.5882 |                 0.6176 |
| DIR@FAR=1e-4       |             0.4706 |                0.5000 |              0.4559 |                 0.4559 |

**Nhận xét:**

- Normalmap + ConvNeXtV2 đạt Rank-1 cao nhất (0.8088), mAP cao nhất (0.8547), TAR@FAR=1e-2 cao nhất (0.7500).
- Normalmap + iResNet18 có Verification AUROC cao nhất (0.9801).
- Albedo + ConvNeXtV2 có EER thấp nhất (0.0719 verification / 0.0725 open-set).
- So với Albedo + iResNet18, Albedo + ConvNeXtV2 cải thiện loss (1.068 vs 2.312), centroid margin (0.180 vs 0.162) và EER (0.0719 vs 0.0853), nhưng Fisher ratio thấp hơn (3.046 vs 3.446).
- AUC bão hòa rất nhanh (Verification AUROC > 0.96 từ sớm) → xác nhận nhu cầu dùng centroid margin, d-prime, Fisher ratio để chọn checkpoint thay vì chỉ dựa vào AUC.

## 5. Cải thiện huấn luyện multi-GPU

### 5.1. Phát hiện GPU, DDP và chia batch theo tải

- Tự phát hiện GPU khả dụng (`sm_count`, VRAM, clock, capability): 1 GPU giữ single path cũ; ≥ 2 GPU tự spawn DDP 1 node.
- `batch_size` là **global batch**, chia cho các GPU theo trọng số tải:

  - `weight_by: auto` benchmark nhanh workload đại diện conv+BN+linear forward/backward trên từng GPU; fallback `theoretical` (SM × clock, băng thông bộ nhớ) rồi `sm`.
  - Hỗ trợ `sm | memory | equal | theoretical | benchmark`; local batch không đều `n_r`.
- Local loss được scale `s_r = W · n_r / N` trước `backward()` để gradient sau all-reduce đúng bằng mean global batch; gradient của cả `MagLinear.weight` được all-reduce trước `optimizer.step()`. Gradient DDP đã được kiểm chứng khớp single tới `~1e-6` khi có scale trên 2 GPU.
- Hỗ trợ `sync_bn`: `single.py` auto bật khi `min(local_batch_sizes) < 32`, `concat.py` mặc định tắt vì backbone frozen/eval. Ở 4 run multi-GPU dưới đây, local batch là 111–145 nên `sync_bn=False` (dùng BatchNorm thường).
- Hỗ trợ `--resume` dùng `last_model.pth` load trên mọi rank trước khi wrap DDP; checkpoint lưu state dict đã unwrap.
- PK sampler (`use_sampler: true`) có bản phân tán `DistributedUniqueIdBatchSampler` cho DDP.

### 5.2. DataLoader và dữ liệu

- Các loader dùng `build_dataloader` chung: `pin_memory`, `persistent_workers`, `prefetch_factor=4`, `worker_init_fn` seed theo rank/epoch, tùy chọn `auto_num_workers`; input chuyển GPU bằng `.to(device, non_blocking=True)`; bật `cudnn_benchmark`.
- `scripts/benchmark_dataloader.py` vẫn có thể dùng để đo throughput DataLoader.

### 5.3. Eval, metric và logging song song

- Forward eval song song trên các rank với eval loader chia shard liên tiếp (`ContiguousDistributedEvalSampler`/`shard_eval_dataloader`) cho `train_eval`, val, test.
- **Gộp val loss + gather**: `evaluate_dataloader` + `forward_eval` chạy một forward duy nhất thay vì `test_epoch` rồi `gather_data`; kết quả khớp bản cũ `max_diff=0.0`, loss eval được all-reduce/gather đúng sample-weighted.
- **Gather tối ưu**: embedding/ids dùng tensor `all_gather` padded thay vì pickle toàn bộ; attrs nhỏ gom object; ghép đúng thứ tự dataset. Mọi rank giữ full embedding để phục vụ bootstrap song song.
- **Bootstrap CI phân tán** trên các rank (kết quả CI giống single, không phụ thuộc số GPU); EVT/GPD fit một lần cho tất cả FAR; eval cuối (centroid, open-set) gọi trên mọi rank, rank 0 chỉ in/log/lưu.
- Open-set đánh giá trên `probe/gallery` tách từ `test_set.csv` theo cột `subset`; `evaluate_open_set` nhận `test_dataloader` và gather embedding một lần rồi tách `probe`/`gallery`.
- Rank 0 vẫn thực hiện TensorBoard, lưu checkpoint/best, early stopping, in metric; các rank khác đồng bộ qua broadcast/barrier.

### 5.4. Hạn chế còn lại

- **Metric core vẫn tính lặp trên từng rank**: `compute_auc_from_data` (pairwise N×N), `_compute_core` centroid, `_compute_open_set`, attribute AUROC chạy đầy đủ trên mỗi rank; bootstrap đã song song nhưng phần core sau mỗi resample vẫn là numpy CPU tuần tự.
- **`compute_auc(train_eval_dataloader)` vẫn forward toàn bộ train mỗi epoch**; chưa overlap eval với epoch sau; gather vẫn giữ full payload trên mọi rank.
- **CPU decode EXR + augmentation vẫn per-rank CPU**; cache đã bỏ nên decode EXR là chi phí đáng kể; `auto_num_workers` mặc định tắt; chưa chuyển augmentation sang GPU.
- `weight_by: auto` chỉ benchmark workload đại diện lúc khởi động, chưa thích nghi động; làm tròn local batch có thể gây lệch nhỏ.
- `sync_bn` concat mặc định tắt; `find_unused_parameters` single bật mặc định; DDP/spawn/SyncBN overhead có thể làm chậm hơn single trên dataset nhỏ hoặc ít epoch.
- Toàn bộ model vẫn replicate đầy đủ trên mỗi GPU (không model-parallel); concat có 2 backbone frozen nhưng vẫn chạy full trên mỗi GPU.
- Chỉ hỗ trợ 1 node (spawn + `CUDA_VISIBLE_DEVICES`), chưa multi-node/torchrun/elastic; chưa có AMP hay gradient accumulation; early stopping state của concat chưa được lưu khi resume.

## 6. Kết quả thí nghiệm multi-GPU

Nguồn: `doc/ai_review/bao_cao_ket_qua_multi_gpu.md`, tổng hợp từ 4 run multi-GPU ngày 2026-12-20 và 4 run single-GPU baseline ngày 2026-12-18 (`runs/photometric_db_new/*`). Huấn luyện 99 epoch, `base_lr=1e-4`, seed 42; single baseline `batch_size=64`, multi-GPU `batch_size=256` toàn cục.

### 6.1. Thông tin run

| Cấu hình             | Run ID                                                    | Môi trường / GPU             | Batch | Best epoch (val `verification_auc`) |
| ---------------------- | --------------------------------------------------------- | ------------------------------- | ----: | ------------------------------------: |
| Albedo + iResNet18     | `single_albedo_iresnet18_multi_gpu_20261220-040457`     | server / GTX 1080 Ti + GTX 1080 |   256 |                           93 (0.9534) |
| Normalmap + iResNet18  | `single_normalmap_iresnet18_multi_gpu_20261220-041441`  | kaggle / 2× Tesla T4           |   256 |                           93 (0.9332) |
| Albedo + ConvNeXtV2    | `single_albedo_convnextv2_multi_gpu_20261220-041058`    | kaggle / 2× Tesla T4           |   256 |                           23 (0.9888) |
| Normalmap + ConvNeXtV2 | `single_normalmap_convnextv2_multi_gpu_20261220-041142` | kaggle / 2× Tesla T4           |   256 |                           32 (0.9695) |

### 6.2. Verification trên test (136 mẫu, 68 ID)

| Chỉ số                  | Albedo + iResNet18 | Normalmap + iResNet18 | Albedo + ConvNeXtV2 | Normalmap + ConvNeXtV2 |
| ------------------------- | -----------------: | --------------------: | ------------------: | ---------------------: |
| Loss/train (epoch 99)     |             3.3443 |                4.0019 |              1.0782 |                 1.0431 |
| Centroid margin           |             0.1284 |                0.1006 |              0.2111 |                 0.1958 |
| Centroid margin CI 95%    |   [0.2513, 0.3494] |      [0.2273, 0.3260] |    [0.3288, 0.4190] |       [0.3163, 0.4115] |
| d-prime                   |             2.6793 |                2.6662 |              3.3753 |                 3.1076 |
| d-prime CI 95%            |   [2.3619, 3.7028] |      [2.3453, 3.5207] |    [2.9352, 4.4632] |       [2.7024, 4.1330] |
| Fisher ratio              |             3.1635 |                2.9822 |              3.9242 |                 3.4860 |
| Fisher ratio CI 95%       |   [2.6706, 3.6815] |      [2.5681, 3.3988] |    [3.3004, 4.5683] |       [2.9483, 4.0621] |
| EER (verification)        |             0.1065 |                0.1037 |              0.0612 |                 0.0730 |
| EER CI 95%                |   [0.0369, 0.1455] |      [0.0433, 0.1311] |    [0.0139, 0.0892] |       [0.0205, 0.1091] |
| Verification AUROC        |             0.9625 |                0.9679 |              0.9886 |                 0.9847 |
| Verification AUROC CI 95% |   [0.9379, 0.9925] |      [0.9526, 0.9917] |    [0.9798, 0.9981] |       [0.9755, 0.9971] |
| TAR@FAR=1e-2              |             0.7500 |                0.6912 |              0.8382 |                 0.8382 |
| TAR@FAR=1e-3              |             0.5441 |                0.4559 |              0.6765 |                 0.6029 |
| TAR@FAR=1e-4              |             0.3676 |                0.2500 |              0.5294 |                 0.5588 |

### 6.3. Open-set trên probe/gallery (68 probe, 68 gallery)

| Chỉ số           | Albedo + iResNet18 | Normalmap + iResNet18 | Albedo + ConvNeXtV2 | Normalmap + ConvNeXtV2 |
| ------------------ | -----------------: | --------------------: | ------------------: | ---------------------: |
| Rank-1             |             0.7353 |                0.7206 |              0.8235 |                 0.7794 |
| Rank-5             |             0.8824 |                0.8676 |              0.9412 |                 0.9412 |
| Rank-10            |             0.9412 |                0.9559 |              0.9706 |                 0.9706 |
| mAP                |             0.8002 |                0.7901 |              0.8801 |                 0.8490 |
| EER                |             0.1060 |                0.1047 |              0.0612 |                 0.0741 |
| Verification AUROC |             0.9625 |                0.9675 |              0.9885 |                 0.9846 |
| DIR@FAR=1e-2       |             0.6912 |                0.6324 |              0.7647 |                 0.7647 |
| DIR@FAR=1e-3       |             0.5294 |                0.4559 |              0.6765 |                 0.6471 |
| DIR@FAR=1e-4       |             0.3235 |                0.2500 |              0.5147 |                 0.5735 |

### 6.4. Nhận xét và so sánh với single-GPU

- **Albedo + ConvNeXtV2** là cấu hình tốt nhất của đợt multi-GPU: d-prime 3.3753, Fisher 3.9242, Verification AUROC 0.9886, EER 0.0612, Rank-1 0.8235, mAP 0.8801, TAR@FAR=1e-2 0.8382, DIR@FAR=1e-2 0.7647 (đồng hạng cao nhất với Normalmap + ConvNeXtV2).
- **Normalmap + ConvNeXtV2** có EER 0.0730, AUROC 0.9847, TAR@FAR=1e-4 cao nhất (0.5588) và DIR@FAR=1e-4 cao nhất (0.5735); Rank-1 0.7794 và mAP 0.8490 thấp hơn Albedo + ConvNeXtV2.
- **iResNet18** kém ConvNeXtV2 ở hầu hết metric trong đợt này; Albedo + iResNet18 nhỉnh hơn Normalmap + iResNet18 về centroid margin, d-prime, Fisher, AUROC, Rank-1, mAP.
- So với baseline single-GPU cùng 99 epoch (`batch_size=64`), kết quả multi-GPU **không đồng nhất**:
  - Albedo + ConvNeXtV2: d-prime/Fisher/TAR cải thiện nhưng EER tăng nhẹ (0.0514 → 0.0612), Rank-1 giảm (0.8676 → 0.8235), mAP giảm (0.9063 → 0.8801), AUROC gần như giữ nguyên.
  - Normalmap + ConvNeXtV2: EER/AUROC/TAR@FAR=1e-4 cải thiện, nhưng Rank-1 giảm nhẹ (0.8235 → 0.7794) và mAP giảm nhẹ (0.8671 → 0.8490).
  - Hai cấu hình iResNet18: đa số metric giảm so với baseline single-GPU.
  - Nguyên nhân có thể do thay đổi `batch_size` 64 → 256 (4×) với cùng `base_lr=1e-4` và cùng 99 epoch, số bước optimizer mỗi epoch giảm mạnh; đồng thời phần cứng và chiến lược DDP khác với run single. Chưa thể quy kết toàn bộ khác biệt cho multi-GPU.

| Cấu hình             |        EER verif | Verification AUROC |          d-prime |           Fisher |           Rank-1 |              mAP |     DIR@FAR=1e-2 |
| ---------------------- | ---------------: | -----------------: | ---------------: | ---------------: | ---------------: | ---------------: | ---------------: |
| Albedo + iResNet18     | 0.0996 → 0.1065 |   0.9726 → 0.9625 | 2.7963 → 2.6793 | 3.3277 → 3.1635 | 0.7206 → 0.7353 | 0.8074 → 0.8002 | 0.6765 → 0.6912 |
| Normalmap + iResNet18  | 0.0837 → 0.1037 |   0.9792 → 0.9679 | 2.7742 → 2.6662 | 3.1433 → 2.9822 | 0.7206 → 0.7206 | 0.8101 → 0.7901 | 0.6324 → 0.6324 |
| Albedo + ConvNeXtV2    | 0.0514 → 0.0612 |   0.9887 → 0.9886 | 3.2921 → 3.3753 | 3.5269 → 3.9242 | 0.8676 → 0.8235 | 0.9063 → 0.8801 | 0.8235 → 0.7647 |
| Normalmap + ConvNeXtV2 | 0.0924 → 0.0730 |   0.9730 → 0.9847 | 2.9709 → 3.1076 | 3.4601 → 3.4860 | 0.8235 → 0.7794 | 0.8671 → 0.8490 | 0.7941 → 0.7647 |

### 6.5. Thời gian huấn luyện

Từ log tính được cả thời gian wall-clock (`started_at` → `finished_at` trong `run_info.json`) và event span từ epoch 1 đến epoch 99 (`logs/events.out.tfevents.*`):

| Cấu hình             | Single-GPU (batch 64)                                                                     | Multi-GPU (batch 256)                                                                 | Tăng tốc theo event span |                      Thời gian tiết kiệm |
| ---------------------- | ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | -------------------------: | ------------------------------------------: |
| Albedo + iResNet18     | 38.30 phút wall / 35.29 phút event / 21.60 s/epoch (Kaggle 1 GPU, log không ghi model) | 28.53 phút wall / 26.36 phút event / 16.14 s/epoch (server: GTX 1080 Ti + GTX 1080) |                     1.34× |                                     −25.3% |
| Normalmap + iResNet18  | 31.17 phút wall / 30.52 phút event / 18.69 s/epoch (local)                              | 42.33 phút wall / 38.82 phút event / 23.77 s/epoch (Kaggle: 2× Tesla T4)           |                     0.79× |                         +27.2% (chậm hơn) |
| Albedo + ConvNeXtV2    | 62.92 phút wall / 61.45 phút event / 37.62 s/epoch (server: GTX 1080 Ti)                | 36.22 phút wall / 32.46 phút event / 19.87 s/epoch (Kaggle: 2× Tesla T4)           |                     1.89× |                                     −47.2% |
| Normalmap + ConvNeXtV2 | 45.50 phút wall / 44.67 phút event / 27.35 s/epoch (local)                              | 47.90 phút wall / 43.76 phút event / 26.79 s/epoch (Kaggle: 2× Tesla T4)           |                     1.02× |                                      −2.0% |
| **Tổng 4 run**  | **177.88 phút wall / 171.92 phút event**                                          | **154.98 phút wall / 141.40 phút event**                                      |           **1.22×** | **−17.8% event span (−12.9% wall)** |

- Quan sát từ log: tổng event span giảm 171.9 → 141.4 phút, tiết kiệm ~30.5 phút (17.8%); wall giảm 177.9 → 155.0 phút, tiết kiệm ~22.9 phút (12.9%).
- **Chưa thể kết luận mức tăng tốc này là do DDP/multi-GPU**, vì:
  1. Không có cặp single/multi nào chạy cùng phần cứng (single chạy local/Kaggle/server khác với multi).
  2. `batch_size` thay đổi 64 → 256; cùng 99 epoch nên số bước optimizer mỗi epoch giảm từ ~32 xuống ~8 bước, ảnh hưởng cả tốc độ lẫn hội tụ.
  3. Thời gian mỗi epoch trong event log bao gồm validation, `compute_auc` trên `train_eval_dataloader` và tính centroid metrics mỗi epoch, không phải riêng forward/backward.
  4. Các run local/Kaggle cũ không ghi rõ model GPU trong `run_info.json`; máy local hiện tại ghi nhận `NVIDIA RTX A2000 8GB Laptop` nhưng log cũ không xác nhận.
- Để có speedup chuẩn cần benchmark đối chứng trên cùng máy, cùng `batch_size`/seed, chỉ đổi `gpu.strategy: single` vs `auto/ddp`; có thể dùng `scripts/benchmark_dataloader.py` để tách bottleneck I/O. Không thể tính thời gian cải thiện so với bảng 159 epoch cũ vì repo không còn log/`run_info` của các run đó.

### 6.6. Lưu ý kỹ thuật và hướng tiếp theo

- **CI centroid margin chưa nằm quanh điểm ước lượng**: ví dụ Albedo + ConvNeXtV2 multi có centroid margin 0.2111 nhưng CI 95% `[0.3288, 0.4190]`; hiện tượng này đã có ở báo cáo cũ. Nguyên nhân nằm ở `bootstrap_ci`: resample theo identity có hoàn lại rồi ghép index, tạo bản sao mẫu trong cùng ID; khi `_compute_core` tính LOO centroid, bản sao của chính mẫu vẫn nằm trong centroid → margin bị thổi phồng. Nên sửa cách resample/khử trùng trước khi dùng cột CI centroid margin trong bài báo.
- Open-set hiện có `n_unknown_probes=0` (toàn bộ probe đều thuộc ID có trong gallery), nên DIR@FAR/verification phản ánh bài toán known-only; cần bổ sung unknown probes nếu muốn đánh giá open-set đúng nghĩa.
- Với multi-GPU nên giữ effective batch 64 (gradient accumulation) hoặc tăng LR theo batch size để so sánh công bằng với baseline single-GPU; nên chạy lặp ≥ 3 seed và báo cáo trung bình ± std.
- Hướng tiếp theo: benchmark single vs DDP có đối chứng trên cùng phần cứng; huấn luyện concat V2/V3; thử backbone lớn hơn/loss khác; bổ sung unknown probes và thêm dataset cross-dataset.
- Kết quả từng run nằm tại `runs/photometric_db_new/<run_id>/final_metrics.json` (gồm `centroid_final` + `open_set` và CI).
