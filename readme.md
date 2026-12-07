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

## Cách chia tập dataset

1. Minh
   1. Chia thành 2 tập chính là train và test. Tập test chia thành 2 tập probe và galery. Thuật toán như sau
      1. Train set: chứa các ids có số phiên chụp là 1, (2-3), (>=8) - theo metadata của Minh. Metadata của Hoàng có nhiều dữ liệu hơn.
      2. Test set (probe/gallery set): chứa các ids có số phiên chụp là (4-7) - theo metadata của Minh
         - Trong đó probe ưu tiên ảnh "đẹp" đầu tiên (probe=emotion=0)
   2. Tuy nhiên khi huấn luyện lại dùng tập test như tập validate. Lúc huấn luyện xong lấy kết quả tập validate làm kết quả huấn luyện sau cùng => Data leak.
2. Chia lại thành 3 tập train, validate, test (galery/probe).
   1. Hướng 1: Cố gắng giữ nguyên cách chia của Minh
      1. Giữ nguyên các id trong tập test(probe/gallery) của Minh
      2. Với các id còn lại ném vào tập train, do dataset nhiều hơn nên có thể có thêm id so với tập của Minh
         1. Chia tiếp tập train theo tỷ lệ
   2. Hướng 2: Chia dataset cân bằng.
      1. Chia lại, đảm bảo cân bằng giữa các label (chia random và chọn seed đảm bảo cân bằng nhất.

## Cách huấn luyện

### Vấn đề với cách huấn luyện cũ

Cách cũ không sử dụng early stopping và dừng train khi đến epoch cuối cùng → Rủi ro overfit. Do huấn luyện theo kiểu open-set FR (id tập train và val khác nhau hoàn toàn), nên không có val_loss, các tham số auc_cosine, auc_euclidean đều gần sấp sỉ là 1 ở trong vài epoch đầu tiên → Không đủ cơ sở đánh giá.

### Metrics mới đề xuất

Sử dụng các metric mới dựa trên cosine similarity giữa embedding và tâm cụm (centroid) của từng ID trên tập validation:

**0. Ký hiệu: Cosine similarity**

Đo góc giữa hai embedding (độc lập với độ lớn norm):

$$
s_{ij} = \cos(\theta_{ij}) = \hat{\mathbf{x}}_i^\top \hat{\mathbf{x}}_j = \frac{\mathbf{x}_i^\top \mathbf{x}_j}{\Vert{}\mathbf{x}_i\Vert{}_2 \Vert{}\mathbf{x}_j\Vert{}_2} \in [-1, 1]
$$

- Cặp cùng ID có xu hướng **$s_{ij} \to 1$**.
- Cặp khác ID có xu hướng **$s_{ij} \to 0$** (hoặc âm nếu góc lớn).

**1. Centroid Margin**

Giả sử tập validation có $N$ mẫu, thuộc về tập các ID phân biệt $\mathcal{C}$ (mỗi ID $c \in \mathcal{C}$ có tập chỉ số mẫu $\mathcal{I}_c$ với $\vert{}\mathcal{I}_c\vert{} \ge 2$). Với mỗi mẫu $i \in \{1, \dots, N\}$, mô hình trích xuất vector embedding $\mathbf{x}_i \in \mathbb{R}^d$ (trước tầng phân loại) và chuẩn hóa L2:

$$
\hat{\mathbf{x}}_i = \frac{\mathbf{x}_i}{\Vert{}\mathbf{x}_i\Vert{}_2 + \epsilon}
$$

Tâm cụm chuẩn hóa của ID $c$ (tính trực tiếp từ các mẫu thuộc ID $c$ trên tập validation, không dùng trọng số FC của tập train):

$$
\mathbf{w}_c = \frac{\sum_{i \in \mathcal{I}_c} \hat{\mathbf{x}}_i}{\left\Vert{}\sum_{i \in \mathcal{I}_c} \hat{\mathbf{x}}_i\right\Vert{}_2 + \epsilon}
$$

Với một mẫu $i$ có nhãn ID là $y_i$:

- Độ tương đồng với tâm cụm của chính ID đó: $s_i^+ = \hat{\mathbf{x}}_i^\top \mathbf{w}_{y_i}$
- Độ tương đồng lớn nhất với tâm cụm của một ID khác (hard negative centroid): $s_i^- = \max_{c \in \mathcal{C},\, c \neq y_i} \hat{\mathbf{x}}_i^\top \mathbf{w}_c$
- Margin của riêng mẫu $i$: $m_i = s_i^+ - s_i^-$

Công thức Centroid Margin:

$$
\text{Centroid Margin} = \bar{m} = \frac{1}{N} \sum_{i=1}^{N} m_i = \frac{1}{N} \sum_{i=1}^{N} \left( \hat{\mathbf{x}}_i^\top \mathbf{w}_{y_i} - \max_{c \neq y_i} \hat{\mathbf{x}}_i^\top \mathbf{w}_c \right)
$$

Ý nghĩa: Đo khoảng cách trung bình giữa mức độ "giống chính tâm ID của mình" và mức độ "giống tâm ID khác gần nhất" của từng mẫu trên tập validation. Vì sao hữu ích khi AUC/accuracy đã bão hòa: Ngay cả khi mọi mẫu đều có $m_i > 0$ (tức phân loại/xếp hạng đã đạt mức rất cao hoặc 100%), việc tiếp tục huấn luyện tốt hơn sẽ kéo mẫu sát tâm ID của nó hơn ($s_i^+$ tăng) và đẩy ra xa tâm ID đối thủ gần nhất ($s_i^-$ giảm). Khi đó $\bar{m}$ tiếp tục tăng, phản ánh biên an toàn (margin) giữa các ID đang rộng ra. Độ phức tạp: Chỉ so từng mẫu với $C$ tâm cụm ($O(N \cdot C)$), nhẹ hơn nhiều so với so sánh mọi cặp ảnh với nhau ($O(N^2)$).

**2. Centroid J (chỉ số phân tách theo tâm cụm)**

Đặt độ lệch chuẩn của các giá trị $m_i$ trên tập validation là:

$$
\sigma_m = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (m_i - \bar{m})^2}
$$

Khi đó Centroid J được định nghĩa là:

$$
\text{Centroid J} = \frac{\bar{m}}{\sigma_m + \epsilon}
$$

Ý nghĩa: Là Centroid Margin đã chuẩn hóa theo độ phân tán ($\sigma_m$) — lấy trung bình margin chia cho độ lệch chuẩn của margin. Vai trò của độ lệch chuẩn $\sigma_m$: $\bar{m}$ chỉ cho biết mức chênh trung bình, còn $\sigma_m$ cho biết sự đồng đều giữa các mẫu. Nếu có nhiều mẫu có $m_i$ thấp (nằm sát ranh giới nhầm lẫn) trong khi vài mẫu khác có $m_i$ rất cao, $\sigma_m$ sẽ lớn và kéo $\text{Centroid J}$ xuống. Ngược lại, khi các cụm embedding co chặt và đồng đều hơn qua các epoch, $\sigma_m$ giảm và/hoặc $\bar{m}$ tăng → Centroid J tăng rõ rệt.

Ứng dụng cho early stopping / chọn checkpoint: Trong bối cảnh dữ liệu nhỏ và sạch khiến các chỉ số ranking dễ chạm trần sớm, Centroid J nhạy hơn với việc tinh chỉnh cấu trúc không gian embedding và độ ổn định của các cụm ID trên tập validation.

### Mối quan hệ giữa hai metric

- **Centroid Margin ($\bar{m}$)** trả lời câu hỏi: Trung bình mỗi mẫu cách tâm ID khác gần nhất bao xa?
- **Centroid J** trả lời câu hỏi: Khoảng cách đó có đồng đều và ổn định trên toàn bộ tập validation hay không?

# C. Thực nghiệm

1. So sánh backbone iresnet và convnext2

| data_type          | iresnet18 | convnext2 |
| ------------------ | --------- | --------- |
| albedo             |           |           |
| normalmap          |           |           |
| normalmap + albedo |           |           |

2. Bật PK sample
3.
