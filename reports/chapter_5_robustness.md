## Thực nghiệm TN06. Đánh giá độ bền vững của mô hình

### Mục tiêu và thiết lập

Thực nghiệm TN06 đo mức thay đổi chất lượng phân loại khi ảnh đầu vào bị thay đổi độ sáng, thêm nhiễu, làm mờ, xoay nhẹ hoặc giảm độ phân giải. Tập đánh giá gồm **600 ảnh test**, với 150 ảnh cho mỗi lớp xe máy, ô tô, xe tải và xe buýt. Danh sách ảnh và nhãn được giữ cố định theo [bảng chia tập của đồ án](../data/splits.csv).

Ảnh sạch, tức ảnh nguồn trước khi áp dụng các biến đổi của TN06, được dùng làm mốc. Mỗi kịch bản được tạo độc lập từ cùng ảnh nguồn ở kích thước gốc. [Script đánh giá](../src/evaluate_robustness.py) thực hiện các biến đổi trong bộ nhớ và giữ nguyên tệp ảnh test. Kịch bản nhiễu Gaussian dùng seed `42` với thứ tự mẫu cố định theo đường dẫn.

Khi TV2 bàn giao mô hình đã chọn trên tập validation, nhóm sẽ dùng cùng trọng số, cùng quy tắc resize và chuẩn hóa, cùng hàm dự đoán cho cả ảnh sạch và ảnh biến đổi. Các ảnh test giữ nguyên nhãn trong tất cả kịch bản. Thiết lập này cho phép so sánh trên cùng 600 mẫu và quy sự thay đổi của điểm số về điều kiện đầu vào trong phạm vi thí nghiệm.

### Kịch bản và bảng kết quả

**Accuracy** là tỷ lệ dự đoán đúng trên toàn bộ mẫu. **Macro-F1** là trung bình F1 của bốn lớp với trọng số bằng nhau. Bảng dùng thang 0–1 cho hai chỉ số. Mức giảm được tính bằng `100 × (điểm ảnh sạch − điểm kịch bản)` và báo cáo theo điểm phần trăm. Giá trị dương biểu thị điểm giảm, còn giá trị âm biểu thị điểm tăng so với ảnh sạch.

*Bảng TN06. Kết quả phân loại theo kịch bản kiểm tra độ bền.*

| Kịch bản | Thiết lập | Số ảnh | Accuracy | Macro-F1 | Giảm accuracy (điểm %) | Giảm macro-F1 (điểm %) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ảnh sạch | Ảnh RGB nguồn | 600 | | | | |
| Giảm sáng | Cộng −35 mức cường độ, giới hạn về 0–255 | 600 | | | | |
| Tăng sáng | Cộng +35 mức cường độ, giới hạn về 0–255 | 600 | | | | |
| Nhiễu Gaussian | Nhiễu cộng theo kênh, trung bình 0 và độ lệch chuẩn 15 | 600 | | | | |
| Làm mờ Gaussian | Kernel 7 × 7, độ lệch chuẩn 1,8 | 600 | | | | |
| Xoay −10° | Quanh tâm ảnh, lấp mép bằng phản chiếu | 600 | | | | |
| Xoay +10° | Quanh tâm ảnh, lấp mép bằng phản chiếu | 600 | | | | |
| Giảm độ phân giải | Giảm một nửa chiều rộng và chiều cao, rồi nội suy về kích thước gốc | 600 | | | | |

Các ô chỉ số chờ kết quả đánh giá từ mô hình của TV2. Sau khi chạy, số liệu được lấy từ `results/robustness/metrics.csv`. Kịch bản có mức giảm accuracy và macro-F1 lớn nhất sẽ được đối chiếu với ảnh minh họa và các lỗi dự đoán tương ứng.

### Minh họa ảnh trước và sau biến đổi

Bốn hình dưới đây dùng mỗi lớp một mẫu từ tập test. Trong mỗi hình, ô đầu tiên là ảnh nguồn, bảy ô còn lại lần lượt là giảm sáng, tăng sáng, nhiễu Gaussian, làm mờ Gaussian, xoay −10°, xoay +10° và giảm độ phân giải. Các hình cho thấy thay đổi về độ sáng, chi tiết và hướng của phương tiện ở từng kịch bản.

![Ảnh xe máy gốc và bảy biến thể kiểm tra độ bền.](../results/robustness/motorcycle-00283126.png)

*Hình TN06.1. Các biến thể trên ảnh xe máy, mã mẫu test 00283126.*

![Ảnh ô tô gốc và bảy biến thể kiểm tra độ bền.](../results/robustness/car-00046366.png)

*Hình TN06.2. Các biến thể trên ảnh ô tô, mã mẫu test 00046366.*

![Ảnh xe tải gốc và bảy biến thể kiểm tra độ bền.](../results/robustness/truck-00062044.png)

*Hình TN06.3. Các biến thể trên ảnh xe tải, mã mẫu test 00062044.*

![Ảnh xe buýt gốc và bảy biến thể kiểm tra độ bền.](../results/robustness/bus-00498864.png)

*Hình TN06.4. Các biến thể trên ảnh xe buýt, mã mẫu test 00498864.*

Nhóm tạo các hình từ ảnh [MIO-TCD Classification](https://tcd.miovision.com/challenge/dataset.html) của Luo và cộng sự theo [giấy phép CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
