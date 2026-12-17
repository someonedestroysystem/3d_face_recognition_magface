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

Tôi giữ nguyên tập train và tập test theo cách chia của Minh.

**Lưu ý về data leak:** Ở code hiện tại, tập test được sử dụng đồng thời làm tập validate trong quá trình huấn luyện, sau đó kết quả trên tập này lại được báo cáo như kết quả test cuối cùng → xảy ra data leak. Do branch này tập trung vào việc dựng lại project của Minh nên tôi giữ nguyên quy trình huấn luyện của Minh.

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
