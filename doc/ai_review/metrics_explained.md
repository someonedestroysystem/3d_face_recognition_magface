# Giải nghĩa các metrics trong project

Tài liệu giải thích ý nghĩa, công thức và cách đọc các metric được cài đặt trong `going_modular/metrics/`.

## 1. Centroid Margin (LOO)

**Công thức:**

$$
m_i = \hat{\mathbf{x}}_i^\top \mathbf{w}_{c}^{-i} - \max_{c' \neq c} \hat{\mathbf{x}}_i^\top \mathbf{w}_{c'}, \qquad \text{Centroid Margin} = \frac{1}{N}\sum_i m_i
$$

- `$\hat{\mathbf{x}}_i$`: embedding L2-normalize của mẫu `$i$`.
- `$\mathbf{w}_c^{-i}$`: centroid leave-one-out của ID `$c$` (trung bình embedding các mẫu cùng ID, **bỏ chính mẫu `$i$`**).
- `$\max_{c' \neq c} \hat{\mathbf{x}}_i^\top \mathbf{w}_{c'}$`: cosine similarity cao nhất giữa mẫu `$i$` và centroid các ID khác (ID gần nhất / khó nhất).

**Ý nghĩa:** Đo biên an toàn trung bình giữa embedding của một ID và centroid ID gần nhất. Margins lớn = mẫu nằm sâu bên trong cụm ID của mình và xa các cụm khác → nhận diện ổn định. Dùng LOO để tránh thổi phồng `$s^+$` (một mẫu so sánh với centroid đã chứa chính nó).

**Cách đọc:** Cao là tốt. `centroid_margin_p5` (percentile 5) và `centroid_margin_min` cho thấy trường hợp kém nhất (worst case).

## 2. d-prime (d')

**Công thức:**

$$
d' = \frac{\mu_{\text{same}} - \mu_{\text{diff}}}{\sqrt{\tfrac{1}{2}\left(\sigma_{\text{same}}^2 + \sigma_{\text{diff}}^2\right)}}
$$

Tính trên phân bố cặp same/different ID (cosine similarity). `$\mu_{\text{same}}$`, `$\sigma_{\text{same}}$` là trung bình/độ lệch chuẩn các cặp cùng ID; `$\mu_{\text{diff}}$`, `$\sigma_{\text{diff}}$` là của các cặp khác ID.

**Ý nghĩa:** Đo độ tách biệt giữa phân bố genuine (cùng ID) và impostor (khác ID) theo lý thuyết tín hiệu-nhiễu (signal detection theory). Lớn hơn = hai phân bố tách biệt rõ hơn → dễ đặt ngưỡng phân loại chính xác. Không bị "game" bằng phép dịch hằng số (khác với `mean/std` thô).

**Cách đọc:** Cao là tốt. `d' >= 1` thường coi là tách biệt bắt đầu rõ; `d' >= 2` tách biệt rất tốt.

## 3. Fisher Ratio (LDA)

**Công thức:**

$$
J = \frac{\operatorname{tr}(S_b)}{\operatorname{tr}(S_w)}
$$

- `$S_b$`: ma trận scatter giữa các lớp (ID).
- `$S_w$`: ma trận scatter trong lớp (ID).
- `tr`: Spur (tổng phần tử chéo chính).

**Ý nghĩa:** Tỉ số phân tán giữa các ID so với phân tán trong mỗi ID. Lớn hơn = cụm các ID xa nhau và mỗi cụm chặt chẽ → khả năng phân biệt ID cao.

**Cách đọc:** Cao là tốt. Dùng để đánh giá chất lượng không gian embedding theo tiêu chí LDA.

## 4. Verification metrics

### EER (Equal Error Rate)

Ngưỡng mà FAR (False Accept Rate, chấp nhận sai impostor) bằng FRR (False Reject Rate, từ chối sai genuine).

**Ý nghĩa:** Tổng quát hóa độ khó của bài toán verification. Semakin thấp = hệ thống tốt hơn.

### Verification AUROC

Diện tích dưới đường cong ROC (Receiver Operating Characteristic) trên các cặp same/different ID, coi similarity là điểm số và nhãn là cùng ID hay không.

**Ý nghĩa:** Khả năng sắp xếp các cặp đúng ID lên trên các cặp khác ID. 1.0 = hoàn hảo, 0.5 = ngẫu nhiên.

**Lưu ý:** Trong tập nhỏ/sạch, AUROC dễ bão hòa về 1 rất nhanh → không đủ tín hiệu để chọn checkpoint, cần kết hợp với EER, TAR@FAR và các metric centroid.

### TAR@FAR (True Accept Rate at False Accept Rate)

Tỉ lệ mẫu genuine được chấp nhận khi ngưỡng được chọn sao cho FAR đạt mục tiêu (1e-2, 1e-3, 1e-4).

**Ý nghĩa:** Ở các mức FAR rất thấp (ứng dụng bảo mật cao), hệ thống còn nhận đúng bao nhiêu phần trăm người hợp pháp. Semantic cao là tốt.

**EVT:** Vì mẫu impostor quá ít để đếm empiric ở FAR thấp, hệ thống fit Generalized Pareto Distribution (GPD) cho đuôi trên của phân bố impostor rồi ngoại suy ngưỡng, thay vì ước lượng thực nghiệm (quá ít mẫu → sai số lớn).

## 5. Open-set identification (probe/gallery)

Gallery gộp thành 1 template/ID (trung bình embedding + L2 normalize), probe giữ từng ảnh.

- **Rank-1 / Rank-5 / Rank-10:** Tỉ lệ probe ID trong gallery có template đúng nằm trong top-1/5/10 kết quả tìm kiếm.
- **CMC (Cumulative Match Characteristic):** Đường cong chỉ số Rank-k theo k.
- **mAP (mean Average Precision):** Trung bình Average Precision qua các probe, đo cả thứ tự và độ chính xác.
- **DIR@FAR (Detection and Identification Rate):** Tỉ lệ probe known được nhận đúng top-1 **và** vượt ngưỡng xác thực tại FAR mục tiêu. Phát hiện được open-set (người không có trong gallery sẽ không được gán nhãn sai).

**Cách đọc:** Rank-1 cao là tốt. CMC/xác định giúp hiểu hệ thống degraded thế nào khi mở rộng danh sách ứng viên.

## 6. Attribute AUROC (one-vs-rest, macro)

Tính AUROC cho mỗi lớp của từng thuộc tính (gender, spectacles, facial_hair, pose, emotion) theo kiểu one-vs-rest, sau đó trung bình macro trên các lớp có mặt trong test.

**Ý nghĩa:** Khả năng phân loại từng lớp thuộc tính. Khác với cách cũ ("correctness vs confidence" = confidence của lớp dự đoán có đúng hay không), đây là AUROC chuẩn của từng lớp.

**Cách đọc:** Cao là tốt. Nếu test thiếu một lớp (ví dụ Pose chỉ có 0,1 nhưng model có lớp 2), hệ thống bỏ qua lớp đó thay để gây lỗi/nan.

## 7. Bootstrap CI (95%)

Tính khoảng tin cậy 95% bằng **cluster bootstrap trên identity**: resample các ID (không resample từng ảnh) có hoàn lại, tính metric trên mỗi mẫu bootstrap, lấy percentile 2.5 và 97.5.

**Ý nghĩa:** Với số ID ít (68 ID test), kết quả trung bình có thể bị lệch bởi nhiễu. CI cho thấy độ tin cậy củametric; nếu CI rộng, kết luận "mô hình A tốt hơn B" chưa chắc chắn.

**Cách đọc:** CI hẹp = kết quả ổn định; CI rộng = cần nhiều dữ liệu hơn trước khi kết luận.

## 8. Bảng tra nhanh

| Metric | Cao/thấp là tốt | Ý nghĩa ngắn |
|--------|----------------|--------------|
| Centroid Margin | Cao | Biên an toàn giữa ID và ID gần nhất |
| d-prime | Cao | Tách biệt phân bố same/different ID |
| Fisher Ratio | Cao | Cụm ID tách biệt và chặt chẽ (LDA) |
| EER | Thấp | Ngưỡng sai chính bằng nhau ở 2 loại lỗi |
| Verification AUROC | Cao | Sắp xếp cặp đúng ID lên trên cặp khác ID |
| TAR@FAR | Cao | Đúng chấp nhận tại FAR mục tiêu |
| DIR@FAR | Cao | Đúng nhận dạng open-set tại FAR mục tiêu |
| Rank-1/5/10 | Cao | Template đúng nằm trong top-k |
| mAP | Cao | Độ chính xác sắp xếp toàn bộ danh sách |
| Attribute AUROC | Cao | Phân loại chuẩn từng lớp thuộc tính |
| Bootstrap CI | Hẹp là ổn định | Khoảng tin cậy 95% theo identity |
