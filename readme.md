# A. Thay đổi so với code của Minh

[github.com/minh4923/FR_Photometric_Stereo/tree/convnext-v2-dev](https://github.com/minh4923/FR_Photometric_Stereo/tree/convnext-v2-dev)

## Xử lý Dataset

1. Minh
   1. Dùng mô hình media phiên bản cũ (mô hình vẫn còn nhúng vào trong thư viện, thư viện kiểu này ngừng hỗ trợ từ 1/3/2023 và đã bị xóa khỏi gói cài đặt python). Thêm 10 điểm mốc ở tròng mắt (iris) và **52 chỉ số biểu cảm khuôn mặt** (nháy mắt, nhếch mép, nhướn mày...)
   2. Thuật toán crop:
      1. Sử dụng bounding box do mediapipe detect, sau đó mở rộng ảnh tối đa để được ô vuông. Tuy nhiên khi khuôn mặt ở gần biên, ảnh không thể mở rộng thành ô vuông nữa lên khi resize sẽ làm thay đổi tỷ lệ khuôn mặt.
   3. Detect Pose: Sử dụng thuật toán SolvePnP. Thuật toán này có độ tin cậy hạn chế landmark 2D được ghép với một bộ điểm mặt 3D cố định; camera dùng tiêu cự `f = width`. Bộ điểm mặt 3D và tiêu cự đước set cố định với mọi khuôn mặt nên Pose thực tế detect ra sẽ có sai lệch. Việc detect pose diễn ra để lọc các ảnh có pose lớn, label này không được đưa vào để huấn luyện mô hình. Tuy nhiên label pose trong dataset không tốt dẫn đến việc học task này không tốt.
2. Cải thiện
   1. Dùng mediapipe phiên bản mới detect được nhiều khuôn mặt hơn.
   2. Cải thiện thuật toán crop bằng cách thêm padding vào để được ô vuông sau đó mới resize. Sử dụng landmark ở vùng mũi làm tâm bounding box để mở rộng.
   3. Thay đổi phương pháp Solve PnP thành sử dụng mô hình 6DRepNet để detect Pose, ghi nhận thấy pose chính xác hơn. Sử dụng label này thay cho label pose trong quá trình nhận diện khuôn mặt.

## Cách chia tập dataset (cập nhật: 2 tập)

Dataset này chỉ dùng **2 tập**:

1. **Train set**: giữ nguyên tập train ban đầu - toàn bộ id KHÔNG thuộc test của Minh.
   - Không chia tiếp 80:20 thành train/val.
   - Không có id test nào lọt vào train.
2. **Test set của dataset này**: gồm `probe` + `gallery`, lưu thành `test_set`.
   - `gallery`: 1 mẫu/id; `probe`: 1 mẫu/id (ưu tiên khác session và `Emotion == 0`).
   - File có cột `subset` = `gallery`/`probe` để đánh giá open-set.
3. Kết quả cuối cùng cần **test lại trên một dataset khác** (cross-dataset). Test của dataset này chỉ dùng để chọn checkpoint/early stopping và báo cáo nội bộ.

Sinh file bằng `preprocess/6_1_Minh_strategy_split.ipynb`. Kết quả hiện tại:

| Split | IDs | Samples | File |
|---|---:|---:|---|
| Train | 363 | 2692 | `train_set.csv` |
| Test (gallery + probe) | 68 | 136 | `test_set.csv` |
| Gallery | 68 | 68 | `gallery_set.csv` |
| Probe | 68 | 68 | `probe_set.csv` |

## Cách huấn luyện

### Vấn đề với cách huấn luyện cũ

Cách cũ không sử dụng early stopping và dừng train khi đến epoch cuối cùng → Rủi ro overfit. Do huấn luyện theo kiểu open-set FR (id tập train và val khác nhau hoàn toàn), nên không có val_loss, các tham số auc_cosine, auc_euclidean đều gần sấp sỉ là 1 ở trong vài epoch đầu tiên → Không đủ cơ sở đánh giá.

### Metrics mới (đã cài đặt trong `going_modular/metrics/`)

Mục tiêu: khi AUC bão hòa trên dataset nhỏ/sạch, vẫn có tín hiệu để chọn checkpoint và báo cáo đúng bản chất open-set.

**1. Centroid Margin (LOO)**

Với mỗi mẫu $i$ thuộc ID $c$:

$$
m_i = \hat{\mathbf{x}}_i^\top \mathbf{w}_{c}^{-i}
      - \max_{c' \neq c} \hat{\mathbf{x}}_i^\top \mathbf{w}_{c'},
\qquad
\text{Centroid Margin} = \frac{1}{N}\sum_i m_i
$$

Trong đó $\mathbf{w}_{c}^{-i}$ là centroid **leave-one-out** (bỏ chính mẫu $i$), tránh thổi phồng $s^+$.
Metric này đo biên an toàn trung bình giữa ID của mình và ID gần nhất.

**2. d-prime (thay cho `centroid_j`)**

$$
d' = \frac{\mu_{\text{same}} - \mu_{\text{diff}}}
{\sqrt{\tfrac12\left(\sigma_{\text{same}}^2 + \sigma_{\text{diff}}^2\right)}}
$$

Tính trên phân bố cặp same/different ID. Có nền tảng signal detection theory, không bị "game" bởi phép dịch hằng số như `mean/std`.

**3. Fisher ratio**

$$
J = \frac{\operatorname{tr}(S_b)}{\operatorname{tr}(S_w)}
$$

Tỉ số scatter between-class / within-class (LDA). Đo cụm có tách biệt và chặt hay không.

**4. Verification + EVT**

- EER, AUROC trên các cặp same/different ID.
- `TAR@FAR` tại FAR = 1e-2, 1e-3, 1e-4.
- Với FAR thấp, dùng **EVT**: fit Generalized Pareto Distribution (GPD) cho đuôi trên của impostor scores rồi ngoại suy ngưỡng, thay vì ước lượng empirical (quá ít mẫu).

**5. Bootstrap CI**

Tất cả metric có CI 95% bằng **cluster bootstrap trên identity** (`n_boot=1000` khi đánh giá cuối; tắt trong training cho nhanh). Với 68 ID, CI là bắt buộc để tránh kết luận từ nhiễu.

**6. Open-set trên probe/gallery**

- Identification: Rank-1, Rank-5, Rank-10, CMC, mAP.
- Verification: EER, AUROC, TAR@FAR.
- Open-set identification: DIR@FAR.
- Gallery gộp 1 template/ID (mean embedding + L2 normalize); probe giữ từng ảnh.
- Attribute AUROC được tính đúng **one-vs-rest** (macro) thay vì "correctness vs confidence".

# C. Thực nghiệm

1. So sánh backbone iresnet và convnext2

| data_type          | iresnet18 | convnext2 |
| ------------------ | --------- | --------- |
| albedo             |           |           |
| normalmap          |           |           |
| normalmap + albedo |           |           |

2. Bật PK sample
3.
