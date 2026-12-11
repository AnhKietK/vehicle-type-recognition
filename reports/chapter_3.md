# Chương 3. Mô tả bài toán và bộ dữ liệu

## 3.1. Bài toán phân loại phương tiện

Đề tài xây dựng hệ thống phân loại ảnh phương tiện thành bốn lớp gồm **xe máy, ô tô, xe tải và xe buýt**. Mỗi mẫu đầu vào là một ảnh có một phương tiện chính. Hệ thống trả về một nhãn dự đoán và hiển thị điểm tin cậy khi mô hình cung cấp được giá trị này. Phạm vi thực nghiệm của chương là phân loại một nhãn trên ảnh đã chứa phương tiện, phù hợp với các ảnh cắt sẵn của MIO-TCD Classification.

Hình 3.1 mô tả luồng từ ảnh đầu vào đến kết quả. Ảnh được đọc bằng OpenCV, chuyển từ BGR sang RGB và đưa về kích thước 224 × 224. Gaussian Blur và CLAHE là các tùy chọn tiền xử lý theo cấu hình thí nghiệm. Bước chuẩn hóa đầu vào tùy thuộc vào mô hình. Các phương án phân loại theo kế hoạch gồm HOG + SVM, CNN và MobileNetV2. Ảnh biên Canny phục vụ minh họa. Tăng cường dữ liệu chỉ được áp dụng khi lấy mẫu từ tập huấn luyện.

![Luồng từ ảnh đầu vào qua tiền xử lý và mô hình đến nhãn phân loại. Hai nhánh phụ là Canny để minh họa và tăng cường dữ liệu cho tập train.](figures/vehicle_classification_pipeline.png)

*Hình 3.1. Pipeline phân loại phương tiện từ ảnh đầu vào. Nguồn hình do nhóm xây dựng.*

## 3.2. Bộ dữ liệu MIO-TCD Classification

### 3.2.1. Nguồn dữ liệu và phạm vi nhãn

MIOvision Traffic Camera Dataset (MIO-TCD) được Luo và cộng sự giới thiệu để nghiên cứu phân loại và định vị đối tượng trong ảnh giao thông [1]. Phần **Classification** gồm 648.959 ảnh cắt từ khung hình camera giao thông ở Canada và Hoa Kỳ, được gán nhãn theo 11 nhóm đối tượng [1], [2]. Các ảnh ghi nhận phương tiện ở nhiều vị trí, thời điểm và điều kiện quan sát. Trang phát hành công bố giấy phép **CC BY-NC-SA 4.0** [2].

Theo tệp `README.txt` đi kèm bản phát hành, bộ Classification có 519.164 ảnh trong `train/` và 129.795 ảnh trong `test/`. Đề tài lấy ảnh từ `train/` vì gói công bố nhãn thật của phần này trong `gt_train.csv`. Tệp nhãn ánh xạ mã ảnh với tên lớp gốc. Nhóm tạo bộ train/val/test riêng cho đồ án từ những ảnh có nhãn này. Vì vậy, tập test của đồ án là một phần của `train/` gốc và kết quả trên đó cần được diễn giải theo cách chia của đề tài.

*Bảng 3.1. Ánh xạ nhãn và số ảnh ứng viên có tệp tương ứng trong gói MIO-TCD.*

| Lớp của đề tài | Nhãn MIO-TCD | Nhãn trong dự án | Số ứng viên |
| --- | --- | --- | ---: |
| Xe máy | `motorcycle` | `motorcycle` | 1.982 |
| Ô tô | `car` | `car` | 260.518 |
| Xe tải | `single_unit_truck` | `truck` | 5.120 |
| Xe buýt | `bus` | `bus` | 10.316 |
| **Tổng** | | | **277.936** |

Lớp xe tải được giới hạn ở xe tải thân liền (`single_unit_truck`) theo định nghĩa nhãn của bộ dữ liệu. Xe tải đầu kéo (`articulated_truck`) và xe bán tải (`pickup_truck`) nằm ngoài ánh xạ bốn lớp. Phạm vi nhãn này cần được giữ nhất quán khi diễn giải kết quả trên ảnh mới.

### 3.2.2. Đặc điểm ảnh được sử dụng

Toàn bộ 4.000 ảnh được giữ lại là ảnh JPEG. Đo trực tiếp trên các tệp ảnh trước resize cho thấy chiều rộng có khoảng 38–720 pixel và trung vị 128 pixel. Chiều cao có khoảng 39–448 pixel và trung vị 102 pixel. Có 3.442 ảnh (86,05%) có ít nhất một chiều nhỏ hơn 224 pixel.

Việc resize tạo đầu vào với kích thước thống nhất cho mô hình, đồng thời có thể làm thay đổi tỷ lệ khung hình. Với các ảnh nhỏ, nội suy làm tăng số pixel nhưng chi tiết quan sát được vẫn phụ thuộc vào ảnh gốc. Đặc điểm này cần được lưu ý khi phân tích các mẫu có phương tiện ở xa, biên mờ hoặc ít chi tiết nhận dạng.

## 3.3. Quy trình lọc và chọn ảnh

Script [prepare_dataset.py](../src/prepare_dataset.py) đọc gói TAR chính thức, đối chiếu `gt_train.csv` với ảnh theo mã trong `train/<nhãn>/` và ánh xạ bốn lớp như Bảng 3.1. Trước khi lấy mẫu, mỗi danh sách ứng viên được sắp xếp theo tên và xáo bằng seed `42` để có thể lặp lại thứ tự duyệt. Lớp ít ứng viên được duyệt trước để ưu tiên lớp có ít lựa chọn hơn nếu xuất hiện ảnh trùng giữa các lớp.

1. **Kiểm tra ảnh lỗi.** Script dùng Pillow để xác minh cấu trúc tệp và giải mã pixel. Ảnh không đọc được bị loại. Ảnh hợp lệ được chuyển sang RGB để so sánh theo cùng một biểu diễn.
2. **Lọc trùng chính xác.** Script tính SHA-256 từ chiều rộng, chiều cao và dữ liệu pixel RGB. Ảnh có cùng dấu vân tay với một ảnh đã giữ lại được tính là trùng hoàn toàn. So sánh trên pixel cho phép phát hiện ảnh có nội dung giống nhau dù tên tệp khác nhau.
3. **Lọc gần trùng.** Script tạo dHash 64 bit bằng cách so độ sáng giữa các pixel kề theo hàng trên ảnh xám đã thu nhỏ về 9 × 8. Một ứng viên bị loại khi có ảnh đã giữ lại thỏa đồng thời hai điều kiện. Khoảng cách Hamming giữa hai dHash không vượt quá 3 bit và sai khác tuyệt đối trung bình theo kênh trên ảnh thu nhỏ RGB 16 × 16 không vượt quá 10 mức trên thang 0–255. Việc so khớp thực hiện xuyên các lớp đã duyệt.
4. **Giữ mẫu cân bằng.** Script dừng duyệt từng lớp khi đủ 1.000 ảnh đạt yêu cầu. Nếu một lớp thiếu ảnh hợp lệ, quy trình có thể giảm số mẫu của các lớp còn lại theo lớp ít nhất để giữ cân bằng. Lần chạy này đạt đủ 1.000 ảnh ở cả bốn lớp.

*Bảng 3.2. Kết quả lọc trên tập ứng viên đã duyệt.*

| Lớp | Đã kiểm tra | Lỗi giải mã | Trùng hoàn toàn | Gần trùng | Giữ lại |
| --- | ---: | ---: | ---: | ---: | ---: |
| Xe máy | 1.023 | 0 | 2 | 21 | 1.000 |
| Ô tô | 1.000 | 0 | 0 | 0 | 1.000 |
| Xe tải | 1.004 | 0 | 0 | 4 | 1.000 |
| Xe buýt | 1.004 | 0 | 0 | 4 | 1.000 |
| **Tổng** | **4.031** | **0** | **2** | **29** | **4.000** |

Kết quả 0 ảnh lỗi giải mã áp dụng cho 4.031 ảnh đã duyệt. Ngưỡng gần trùng có thể bỏ sót ảnh cùng phương tiện nếu góc chụp, vùng cắt hoặc độ sáng thay đổi đủ lớn. Việc lọc ảnh trùng diễn ra trước khi chia tập để giảm khả năng ảnh tương tự xuất hiện ở cả tập học và tập đánh giá. Quy trình hiện chia theo từng ảnh với phân tầng theo nhãn, nên kết quả đánh giá chưa đo được mức khái quát hóa sang các camera hoặc tuyến đường được giữ riêng.

## 3.4. Chia tập và phân bố dữ liệu

Sau bước lọc, script xáo các ảnh đã chọn trong từng lớp bằng bộ sinh số ngẫu nhiên khởi tạo với seed `42`. Mỗi lớp được chia theo tỷ lệ **70% train, 15% val và 15% test**. Phân tầng theo nhãn giúp cả ba tập đều có đủ bốn lớp và giữ tỷ trọng mỗi lớp ở mức 25% trong từng tập.

- **Train.** Dùng để ước lượng tham số mô hình. Các biến thể do tăng cường dữ liệu được sinh từ ảnh thuộc tập này khi huấn luyện.
- **Val.** Dùng để theo dõi quá trình huấn luyện, chọn siêu tham số và chọn cấu hình tiền xử lý.
- **Test.** Dùng để đánh giá cấu hình đã chốt. Số ảnh trong tập này được cố định trước khi thực nghiệm.

*Bảng 3.3. Số ảnh theo lớp và tập, đếm từ [splits.csv](../data/splits.csv).*

| Lớp | Train | Val | Test | Tổng |
| --- | ---: | ---: | ---: | ---: |
| Xe máy | 700 | 150 | 150 | 1.000 |
| Ô tô | 700 | 150 | 150 | 1.000 |
| Xe tải | 700 | 150 | 150 | 1.000 |
| Xe buýt | 700 | 150 | 150 | 1.000 |
| **Tổng** | **2.800** | **600** | **600** | **4.000** |

![Biểu đồ cột nhóm của bốn lớp. Mỗi lớp có 700 ảnh train, 150 ảnh val và 150 ảnh test.](figures/dataset_distribution.png)

*Hình 3.2. Phân bố ảnh theo lớp và tập dữ liệu. Nguồn số liệu lấy từ bảng chia tập của đề tài.*

Bảng kê [splits.csv](../data/splits.csv) có ba cột `image_path`, `label` và `split`. Mỗi đường dẫn ảnh xuất hiện một lần và chỉ định đúng một tập. Bảng kê này là nguồn chung khi nạp ảnh cho các mô hình và khi tạo [bảng thống kê phân bố](../results/dataset_statistics.csv). Số ảnh trong Bảng 3.3 được tính trên các mẫu đã chọn trước bước tăng cường dữ liệu. Phân bố cân bằng hỗ trợ so sánh kết quả giữa bốn lớp, trong khi tỷ lệ lớp trên ảnh giao thông thực tế có thể thay đổi theo địa điểm và thời gian.

## Tài liệu tham khảo của chương

[1] Z. Luo *et al.*, “MIO-TCD: A New Benchmark Dataset for Vehicle Classification and Localization,” *IEEE Transactions on Image Processing*, vol. 27, no. 10, pp. 5129–5141, Oct. 2018. [DOI 10.1109/TIP.2018.2848705](https://doi.org/10.1109/TIP.2018.2848705).

[2] Miovision, “MIO-TCD Dataset,” truy cập ngày 11/12/2026. [Trang phát hành dữ liệu và giấy phép](https://tcd.miovision.com/challenge/dataset.html).
