

Tôi đang huấn 1 project nhận diện khuôn mặt là project này. Mô tả qua như sau

- Dùng MTL Face với các head: id (task chính), gender, facialhair, spectales, emotion, pose
- Tôi sử dụng magface loss kết hợp với 2 metrics được AI đề xuất tôi không biết nó đã tồn tại chưa. Đó là centroid_margin và centroid_j. bởi vì dùng auc thì bão hòa rất nhanh
- Tôi sử dụng train với dữ liệu 3D normalmap với albedo lấy từ tập Photometric DB 453 khá nổi. Do quá ít id và chất lượng ảnh tốt nên huấn luyện vài epoch auc đã gần chạm 1, tôi phải sử dụng thêm 2 metrics kia mới biết dừng train thế nào
- Tôi sử dụng 6drepnet để detect thêm các góc pose như yaw, pitch, ... do label pose của dataset gốc chỉ đánh dấu 0,1,2,3,4,5 nhằm cải thiện task pose trong quá trình nhận diện (chưa train) qua đó cải thiện task nhận diện id.
  Tôi muốn bài báo được accept ở hội nghị lớn thì cần tiếp thu cải thiện những gì.
- Dataset nên huấn luyện thêm trên tập nào nữa hay thế này là đủ
- Cải thiện thêm công thức gì
- Đã có hướng đi mới mạnh hơn mạng MTL Face chưa, nếu có thì có nên áp dụng vào đây không.
  Có các hội nghị khoa học nào, bài project này của tôi viết như thế nào để có thể được accept trong hội nghị tốt nhất


Đã đọc code và số liệu thực tế trong repo. Trước khi trả lời, tóm tắt hiện trạng tôi xác nhận được:

- `Photometric_DB_New`: 440 ID, ~3051 session. Split hiện tại: **train 301 ID / 2364 mẫu**, **val 65 ID / 374 mẫu**, **probe 42 ID / 248 mẫu**, **gallery 65 ID / 65 ảnh** (1 ảnh/ID).
- Pipeline: `MTLFaceRecognition` + `ConcatMTLFaceRecognitionV2/V3`, loss `WeightClassMagLoss` (MagFace + alpha theo tần suất lớp), early stopping đa metric (`MultiMetricEarlyStopping`).
- `centroid_metrics.py` tính centroid **có chính mẫu đang xét**, rồi `centroid_j = mean(m)/std(m)`.
- Pose head đang là **phân loại 3 lớp**, trong khi CSV đã có `Pose_Roll/Pitch/Yaw` liên tục nhưng chưa dùng để train.
- `roc_auc.py` tính "AUC thuộc tính" từ **đúng/sai của dự đoán vs confidence**, không phải AUROC one-vs-rest chuẩn.

Đánh giá thẳng: với hiện trạng này, nếu submit nguyên bản vào CVPR/ICCV/ECCV/NeurIPS gần như chắc chắn bị reject, không phải vì code kém mà vì **dataset quá nhỏ + đánh giá chưa đủ chặt + novelty chưa được chứng minh**. Mục tiêu thực tế và vẫn rất tốt là **IJCB / FG / BTAS / ICB / WACV / 3DV**, sau đó mở rộng lên **IEEE TBIOM / TIFS**.

---

## 1. Vấn đề lớn nhất sẽ bị reviewer đánh

1. **Dataset nội bộ, nhỏ, một domain, một cảm biến, cooperative.** 301 ID train là rất ít so với FR hiện đại (MS1M 85K ID, Glint360K 360K ID). Kết luận "AUC ~1" bị xem là do dữ liệu dễ, không phải do phương pháp.
2. **AUC bão hòa** đúng như bạn nói, nhưng cách xử lý hiện tại (2 metric centroid) chưa đủ sức thuyết phục vì:
   - `centroid_j = mean/std` **có thể bị "game"**: cộng hằng số vào mọi margin thì mean tăng, std giữ nguyên → J tăng dù phân tách không tốt hơn. Khi std→0 thì J→∞.
   - Centroid **tính cả mẫu đang xét** (`centroid_metrics.py:23`) → `s+` bị thổi phồng, đặc biệt gallery 1 ảnh/ID.
   - Chưa chứng minh metric này **tương quan với metric test thật** (EER/TAR@FAR/Rank-1) trên tập test chưa từng dùng.
3. **Thiếu baseline và ablation chuẩn.** Chưa thấy so sánh ArcFace/CosFace/AdaFace, chưa ablate từng modality, chưa ablate GRL/domain-adaptation, chưa ablate alpha weight.
4. **Metric thuộc tính chưa chuẩn** (`roc_auc.py:45`): đang đo "confidence có dự đoán đúng không", không phải AUROC của từng lớp. Reviewer biometrics sẽ bắt lỗi này.
5. **Chưa có bằng chứng hệ thống chạy trên ảnh 2D thường** (điện thoại/camera). Nếu chỉ chạy trên normal map từ lab scanner thì phạm vi ứng dụng rất hẹp.
6. **Novelty chưa rõ**: "áp MTLFace + MagFace lên dataset nhỏ + thêm 2 metric" là incremental. Cần một trong ba trục novelty mạnh hơn (bên dưới).

---

## 2. Dataset: có nên thêm không? Nên, và đây là mức tối thiểu

Không thể chỉ dùng Photometric DB 453 cho một bài hội nghị tốt. Hướng đúng là **3 tầng dữ liệu**:

| Mục đích         | Dataset nên thêm                                                                                       | Vì sao                                                                        |
| ------------------- | -------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| Pretrain / scale    | MS1M-RetinaFace, Glint360K, WebFace260M, VGGFace2, CASIA-WebFace                                         | Tăng số ID, học embedding tổng quát                                       |
| Verification chuẩn | LFW, CFP-FP, AgeDB-30, CALFW, CPLFW                                                                      | Bảng so sánh quen thuộc, reviewer muốn thấy                               |
| Open-set            | IJB-B, IJB-C                                                                                             | Báo cáo **TAR@FAR=1e-3/1e-4**, đúng bản chất "AUC bão hòa"       |
| 3D / normal map     | **FaceScape** (938 ID, ~18k scan), FRGC v2, Bosphorus, BU-3DFE, CASIA 3D, Lock3DFace, KinectFaceDB | Miền 3D thật, có geometry/normal                                            |
| Thuộc tính        | CelebA, FairFace, IMDB-Face, RAF-DB, AffectNet                                                           | Nhãn gender/glasses/emotion/facial hair tốt hơn nhãn nhị phân hiện tại |
| Pose                | AFLW2000-3D, 300W-LP, BIWI                                                                               | Có pose liên tục để train regression                                      |
| Synthetic           | DigiFace-1M, FaceSynthetics, render từ 3DMM (BFM/FLAME)                                                 | Sinh normal map + albedo + relight vô hạn                                    |

**Điểm quan trọng nhất về mặt kỹ thuật:** bạn đã có **albedo + normal map**, nên có thể **relight vật lý (Lambertian)** để sinh vô hạn ảnh dưới các hướng sáng khác nhau. Đây vừa là augmentation mạnh, vừa là một **đóng góp khoa học** ("physically-based relighting augmentation cho FR") rẻ và đúng bản chất photometric stereo. Nên làm.

**Về khoảng cách domain 2D ↔ normal map:** các dataset 2D không có normal map. Có 3 cách xử lý, nên chọn 1–2:

- Train **modality-agnostic** + dùng bộ ước lượng normal (3DDFA-V2 / DECA / Deep3DFaceRecon) lúc inference.
- **Cross-modal distillation**: teacher RGB → student normal-map.
- **Render synthetic normal** từ mesh 3D để lấp domain.

Nếu không có ít nhất **một đánh giá cross-dataset** (ví dụ train Photometric → test FRGC/Bosphorus/FaceScape), reviewer sẽ nói mô hình chỉ overfit lab scanner.

---

## 3. Công thức / metric: sửa cụ thể

### 3.1 Sửa centroid metrics hiện tại

**a) Leave-one-out centroid** (bắt buộc):

$$
\mathbf{w}_{y_i}^{-i}=\text{norm}\Big(\sum_{j\in\mathcal I_{y_i},\,j\neq i}\hat{\mathbf x}_j\Big)
$$

Dùng cái này cho `s+`. Nếu ID chỉ có 1 mẫu thì loại khỏi metric hoặc dùng centroid của các mẫu augment.

**b) `centroid_j` nên thay bằng metric chuẩn, có nền tảng lý thuyết:**

- **d-prime (signal detection theory)** — chuẩn cho separability:

$$
d'=\frac{\mu_{\text{same}}-\mu_{\text{diff}}}{\sqrt{\tfrac12(\sigma_{\text{same}}^2+\sigma_{\text{diff}}^2)}}
$$

dùng phân bố cặp same/diff (không phải max-centroid), ổn định hơn và không bị shift hằng số.

- **Fisher / Generalized Discriminant Ratio**:

$$
J=\frac{\operatorname{tr}(S_b)}{\operatorname{tr}(S_w)},\quad
S_b=\sum_c n_c(\mu_c-\mu)(\mu_c-\mu)^\top,\quad
S_w=\sum_c\sum_{i\in c}(\hat x_i-\mu_c)(\hat x_i-\mu_c)^\top
$$

Đây chính là "centroid margin chuẩn hóa theo độ tán xạ" nhưng có ý nghĩa thống kê rõ ràng, reviewer biết và chấp nhận.

- **Margin theo góc (độ)** thay vì cosine thô, để so trực tiếp với margin `m` của MagFace.

**c) Nếu muốn giữ "centroid_j" như đóng góp mới**, phải:

- Chứng minh **tương quan hạng (Spearman) với EER/TAR@FAR/Rank-1 trên test chưa dùng để early stop**.
- Chứng minh **không bão hòa** qua nhiều epoch/backbone/modality.
- So sánh với d-prime, Fisher, Davies–Bouldin, silhouette, NCM accuracy.
- Có **bootstrap CI 1000 lần**; với 65 ID, khoảng tin cậy rất rộng, không có CI là không đủ.

**d) Bỏ "chọn best theo mean"**: dùng **min margin / percentile 5** hoặc **worst-identity margin**. Lỗi thật nằm ở đuôi phân bố, mean che mất.

### 3.2 Hướng mạnh hơn để giải "AUC bão hòa": Extreme Value Theory (EVT)

Đây là hướng tôi khuyên mạnh nhất cho phần metric:

- Fit **Weibull tail** lên phân bố impostor scores để ước lượng **TAR@FAR cực thấp (1e-4, 1e-5)** mà không cần hàng triệu cặp.
- Liên hệ với **OpenMax / Meta-Recognition / open-set EVT calibration**.
- Báo cáo kèm CI. Cái này giải đúng bài toán "dữ liệu nhỏ, AUC chạm trần", có nền tảng lý thuyết, và là novelty bền hơn `mean/std`.

### 3.3 Sửa các lỗi đánh giá khác

- `roc_auc.py`: thay "attribute AUC" bằng **AUROC one-vs-rest** cho từng lớp, hoặc bỏ và dùng **accuracy/F1/mAP**.
- Báo cáo **Rank-1, CMC, mAP, EER, TAR@FAR** trên probe/gallery (đúng protocol open-set), không chỉ AUC pairwise trên val.
- **Identity-disjoint k-fold (5-fold)** thay vì 1 split 65 ID; báo mean±std. Với 42–65 ID, một split là quá nhiễu.
- Sửa early stopping: hiện `all_metrics_stalled` khởi tạo `True` rồi hạ xuống nếu có counter < patience — logic chạy được nhưng nên viết rõ, và **không chọn checkpoint trên cùng val dùng để báo cáo**; cần test hoàn toàn tách biệt (bạn đã có probe/gallery, giữ nguyên).
- `WeightClassMagLoss` cộng alpha vào cả CE và `loss_g`, giới hạn [0.3,1] — phải **ablate alpha on/off**; nếu không có ablation, reviewer coi là tuning tùy ý.

---

## 4. Đã có hướng mạnh hơn MTLFace chưa? Có, nhưng đừng thay hoàn toàn

Các hướng mạnh hơn / hiện đại hơn (2022–2025):

| Nhóm            | Công trình                                                                             | Ghi chú                                                                                                                     |
| ---------------- | ---------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| Loss FR          | **AdaFace** (CVPR'22), ElasticFace, CurricularFace                                 | AdaFace dùng quality-adaptive margin, phù hợp ảnh chất lượng biến thiên; nên là baseline bắt buộc cạnh MagFace |
| Multi-task face  | **FaRL** (CVPR'22), **SwinFace** (TPAMI'24), **FaceXFormer** (CVPR'24) | Unified transformer cho nhiều task face; mạnh hơn MTLFace về kiến trúc                                                 |
| FR SOTA          | UniFace, TransFace, TOP-Face                                                             | Backbone/loss mới                                                                                                           |
| 3D FR            | Deep 3D FR, PointNet/Transformer trên 3DMM, 3D-aware FR                                 | Đúng miền của bạn                                                                                                       |
| Foundation model | FaRL/CLIP-based face, LoRA adapt                                                         | Có thể adapt lên normal map                                                                                               |

**Khuyến nghị:** giữ MTLFace làm **baseline chính** (để so sánh công bằng và bám novelty), thêm **AdaFace** làm baseline loss và **một framework multi-task hiện đại (FaRL/FaceXFormer/SwinFace)** để chứng minh phần 3D + pose + metric của bạn **transfer được**. Đừng thay kiến trúc rồi nhận đó là đóng góp — reviewer sẽ hỏi "vậy đóng góp của bạn là gì?".

**Đóng góp nên nhắm (chọn 1 trục chính + 2 phụ):**

1. **3D photometric cues (normal + albedo) cho multi-task FR**: fusion đa modality + relighting augmentation + cross-dataset.
2. **Pose-aware learning**: dùng pose liên tục từ 6DRepNet (regression + FiLM conditioning / pose-aware sampling) thay vì 3 lớp; chứng minh cải thiện ID dưới yaw lớn.
3. **Saturation-robust evaluation**: centroid metrics có chuẩn hóa + EVT tail + CI, validate trên test tách biệt.

---

## 5. Hội nghị / tạp chí nên nhắm

**Thực tế và phù hợp nhất (nên nộp trước):**

- **IJCB** (International Joint Conference on Biometrics) — đúng nhất cho FR.
- **FG** (IEEE Face & Gesture), **BTAS**, **ICB** (IAPR).
- **WACV**, **3DV**, **BMVC**, **ACCV**, **ICPR**, **ICIP**.

**Workshop để lấy feedback sớm:** CVPR/ICCV **AMFG**, **Biometrics Workshop**.

**Tạp chí (bản mở rộng sau hội nghị):**

- **IEEE TBIOM** (rất hợp), **IEEE TIFS**, **Pattern Recognition**, **Image and Vision Computing**, **Computers & Graphics**.
- TPAMI/CVPR/ICCV/ECCV/NeurIPS main track: chỉ nên nhắm nếu có thêm dataset lớn + cross-dataset + novelty rõ; hiện tại chưa đủ.

**Chiến lược:** nộp IJCB/FG/BTAS trước → nếu reject, mở rộng (thêm dataset, thêm baseline, thêm phân tích) và nộp TBIOM/TIFS. Đừng nhắm thẳng CVPR main.

Lưu ý: tôi không đưa deadline cụ thể vì chúng đổi theo năm; hãy kiểm tra trang chính thức của từng hội nghị.

---

## 6. Viết paper thế nào để có cửa accept

**Cấu trúc và nội dung bắt buộc:**

1. **Abstract**: bài toán → gap (FR hiện đại cần dữ liệu lớn; 3D photometric + pose + đánh giá bão hòa chưa được giải quyết) → 3 đóng góp.
2. **Introduction**: nêu rõ 3 đóng góp, kèm 1 hình teaser cho thấy normal map giúp gì (ví dụ cùng ID khác ánh sáng).
3. **Related work**: FR losses (ArcFace/CosFace/MagFace/AdaFace), MTL face (MTLFace/FaRL/SwinFace), 3D FR, **evaluation metrics & saturation** (AUC, EER, TAR@FAR, d-prime, Fisher, EVT).
4. **Method**: formulation rõ ràng; định nghĩa **centroid margin/j có LOO + chuẩn hóa**, chứng minh tính chất; pose regression + conditioning; relighting.
5. **Experiments**: protocol identity-disjoint, ≥3 seed, mean±std, CI; bảng ablation từng thành phần; baseline; cross-dataset.
6. **Analysis**: worst-ID, ảnh lỗi, ảnh hưởng yaw/ánh sáng.
7. **Limitations & Ethics**: dataset nhỏ, dữ liệu khuôn mặt, consent.
8. **Reproducibility**: seed, hyperparam, split, code.

**Bảng ablation tối thiểu reviewer sẽ đòi:**

| Ablation                                      | Mục đích                 |
| --------------------------------------------- | --------------------------- |
| RGB vs normal vs albedo vs fusion             | Chứng minh giá trị 3D    |
| Pose 3 lớp vs pose liên tục vs không pose | Chứng minh pose-aware      |
| GRL/DA on/off                                 | Chứng minh disentanglement |
| MagFace vs ArcFace vs AdaFace                 | Chứng minh loss            |
| alpha weight on/off                           | Chứng minh weighting       |
| AUC-based ES vs centroid-based ES vs EVT      | Chứng minh metric          |
| iresnet vs convnext                           | Chứng minh backbone        |

**Checklist chống reject:**

- [ ] Không data leak (bạn đã sửa — nêu rõ trong paper).
- [ ] Test set không dùng cho bất kỳ lựa chọn nào.
- [ ] ≥3 seed + CI + paired test.
- [ ] Ít nhất 1 cross-dataset.
- [ ] Ít nhất 1 baseline hiện đại ngoài MTLFace/MagFace.
- [ ] Chứng minh metric mới tương quan với metric test thật.
- [ ] Novelty search kỹ (từ khóa: "photometric stereo face recognition", "normal map face recognition", "albedo normal face recognition", "multi-task face recognition pose", "centroid margin face recognition", "AUC saturation face recognition"). Nếu đã có bài tương tự, phải reposition.

---

## 7. Kế hoạch ưu tiên (theo impact/công sức)

**P0 — bắt buộc trước khi viết:**

1. Sửa metric: LOO centroid, thay `centroid_j` bằng d-prime/Fisher, thêm EVT + bootstrap CI.
2. Đánh giá đúng open-set: Rank-1, CMC, mAP, EER, TAR@FAR trên probe/gallery; sửa attribute AUROC.
3. 5-fold identity-disjoint + 3 seed.
4. Ablation modality / pose / GRL / alpha / loss.
5. Thêm ít nhất 1 dataset ngoài (FRGC v2 hoặc Bosphorus hoặc FaceScape render) + synthetic relighting.

**P1 — tăng sức nặng:**
6. Pose regression liên tục + FiLM/pose-conditioned; so với 3 lớp.
7. Baseline AdaFace + FaRL/FaceXFormer/SwinFace.
8. Pipeline inference 2D (3DDFA-V2/DECA) để chứng minh ứng dụng thật.

**P2 — nếu còn thời gian:**
9. Foundation model + LoRA adapt trên normal map.
10. Phân tích độ trễ/triển khai; release split/code.

---

## 8. Lưu ý code cụ thể nên sửa

- `going_modular/metrics/centroid_metrics.py:23` — centroid gồm chính mẫu → LOO.
- `going_modular/metrics/centroid_metrics.py:45` — `mean/std` gameable → d-prime/Fisher + CI.
- `going_modular/metrics/roc_auc.py:45` — "attribute AUC" là correctness-vs-confidence, không phải AUROC.
- `going_modular/model/head/pose.py` + `MultiTaskLoss.py:22` — pose 3 lớp; nên regression từ `Pose_Roll/Pitch/Yaw` (đã có trong CSV).
- `going_modular/loss/WeightClassMagLoss.py:32` — alpha theo tần suất cần ablation.
- `going_modular/utils/MultiMetricEarlyStopping.py:113` — logic dừng khi *tất cả* metric stalled; nên định nghĩa rõ tiêu chí và tách val/test.

Tóm lại: **dữ liệu hiện tại chưa đủ**, **metric cần được làm chặt và validate**, và **novelty phải dịch từ "dùng MTLFace+MagFace" sang "3D photometric + pose-aware + đánh giá saturation-robust"**. Nếu làm đủ P0 + P1, mục tiêu **IJCB/FG/BTAS** là hoàn toàn khả thi; **TBIOM/TIFS** là bước mở rộng tự nhiên.
