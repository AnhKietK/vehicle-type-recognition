# Nhật ký TV1 — chuẩn bị dữ liệu MIO-TCD

## 11/12/2026 — Chọn nguồn và viết quy trình

- Chọn [MIO-TCD Classification](https://tcd.miovision.com/challenge/dataset.html) cho bài toán phân loại bốn loại xe. Bộ [Kaggle thầy gửi](https://www.kaggle.com/datasets/sshikamaru/car-object-detection) chỉ chú thích khung bao ô tô.
- Nguồn MIO-TCD công bố giấy phép [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) và yêu cầu trích dẫn [Luo và cộng sự, IEEE TIP 2018](https://doi.org/10.1109/TIP.2018.2848705).
- Dùng nhãn trong `gt_train.csv` để tìm ảnh tương ứng trong `train/<nhãn>/` của gói chính thức. Giữ `motorcycle`, `car`, `bus` và ánh xạ `single_unit_truck` thành `truck`. Tập `test/` của nhà phát hành không có nhãn thật trong gói.
- Thêm `src/prepare_dataset.py`. Script kiểm tra khả năng giải mã ảnh, so SHA-256 trên pixel RGB để phát hiện trùng nội dung, rồi dò ảnh gần trùng bằng dHash 64 bit (khoảng cách Hamming tối đa 3) và sai khác trung bình trên thumbnail RGB 16×16 (tối đa 10 trên thang 0–255). So khớp xuyên lớp trước khi chia tập. Phép dò gần trùng chỉ phát hiện các ảnh đủ giống theo hai ngưỡng này.
- Script xáo thứ tự ứng viên với seed 42, duyệt đến khi đủ tối đa 1.000 ảnh hợp lệ mỗi lớp, sau đó chia theo từng lớp 70% train, 15% val và 15% test. Nếu có lớp thiếu mẫu, script giảm số ảnh của cả bốn lớp xuống theo lớp ít nhất để giữ cân bằng.
- Kiểm thử bằng gói TAR nhỏ có ảnh lỗi, thiếu, trùng tuyệt đối và gần trùng. Hai lần chạy cùng seed cho `splits.csv` giống nhau.

## Chạy lại

Tải [gói Classification chính thức](https://tcd.miovision.com/static/dataset/MIO-TCD-Classification.tar) vào `data/raw/MIO-TCD-Classification.tar`. Chạy từ thư mục gốc bằng Python có Pillow. Lần chạy tại đây sử dụng Python 3.12 và Pillow 13.0.0.

```powershell
python -m pip install Pillow==13.0.0
python src/prepare_dataset.py --per-class 1000 --seed 42
```

`data/splits.csv` có ba cột `image_path`, `label`, `split`. Đường dẫn ảnh tương đối với thư mục gốc repo. Ảnh được chép nguyên tệp vào `data/processed/mio-tcd/<label>/`. Quy tắc `.gitignore` hiện có bỏ qua gói nguồn và ảnh nhưng cho phép theo dõi manifest. Thành viên khác dùng gói gốc và chạy cùng cấu hình để có các ảnh tương ứng với manifest.

## Kết quả trên dữ liệu thật

Đã tải gói Classification chính thức (`3.117.240.320` byte) và chạy với seed `42`. Script dừng kiểm tra từng lớp khi đủ số mẫu, nên cột lỗi giải mã chỉ phản ánh các ảnh đã kiểm tra.

| Nhãn | Ứng viên | Đã kiểm tra | Lỗi giải mã | Trùng | Gần trùng | Train | Val | Test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `motorcycle` | 1.982 | 1.023 | 0 | 2 | 21 | 700 | 150 | 150 |
| `car` | 260.518 | 1.000 | 0 | 0 | 0 | 700 | 150 | 150 |
| `truck` | 5.120 | 1.004 | 0 | 0 | 4 | 700 | 150 | 150 |
| `bus` | 10.316 | 1.004 | 0 | 0 | 4 | 700 | 150 | 150 |
| **Tổng** | **277.936** | **4.031** | **0** | **2** | **29** | **2.800** | **600** | **600** |

Đã kiểm tra lại cả 4.000 đường dẫn, giải mã từng ảnh, đối chiếu nhãn với `gt_train.csv`, kiểm số lượng theo tập và chạy lại bộ kiểm tra trùng trên toàn bộ ảnh đã chọn.

- SHA-256 của gói nguồn: `0cf70c660f399aef05d069d9c993e2e3f89e887c823c781d3064fee3b2e6979c`
- SHA-256 của `data/splits.csv`: `a841c2c5922a1ddb82f96fd5aca5b9a5d1f7179782ce5a58df4a9f647b911ebb`

## 11/12/2026 — Tiền xử lý và minh họa trước/sau

- Thêm `src/preprocessing.py` để đọc ảnh bằng OpenCV, chuyển BGR sang RGB `uint8` và resize trực tiếp về 224 × 224. Resize dùng `INTER_AREA` khi thu nhỏ cả hai chiều và `INTER_LINEAR` khi có chiều cần phóng lớn. Ảnh có thể đổi tỷ lệ khung hình khi đưa về hình vuông.
- Gaussian Blur dùng kernel 5 × 5 để làm mượt. CLAHE cân bằng tương phản cục bộ trên kênh sáng L của LAB với `clipLimit=2.0` và lưới 8 × 8. Canny chạy trên ảnh xám với hai ngưỡng 50 và 150, xuất ảnh biên một kênh để minh họa.
- Mỗi ảnh minh họa có năm ô gồm ảnh gốc, ảnh RGB đã resize và ba kết quả xử lý riêng từ cùng ảnh đã resize. Bốn mẫu được chọn thủ công từ tập `train`, mỗi lớp một ảnh.

| Lớp | ID ảnh gốc | Ảnh minh họa |
| --- | --- | --- |
| Xe máy | `00045294` | [motorcycle-00045294.png](results/preprocessing/motorcycle-00045294.png) |
| Ô tô | `00022041` | [car-00022041.png](results/preprocessing/car-00022041.png) |
| Xe tải | `00093010` | [truck-00093010.png](results/preprocessing/truck-00093010.png) |
| Xe buýt | `00336878` | [bus-00336878.png](results/preprocessing/bus-00336878.png) |

Các ảnh minh họa được tạo từ [MIO-TCD Classification](https://tcd.miovision.com/challenge/dataset.html) của [Luo và cộng sự](https://doi.org/10.1109/TIP.2018.2848705) và chia sẻ theo [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

Để tạo lại một hình từ thư mục gốc repo, chạy với Python có OpenCV và Pillow. Lần chạy này dùng Python 3.12, OpenCV 5.0.0 và Pillow 13.0.0.

```powershell
python -m pip install opencv-python Pillow
python src/preprocessing.py data/processed/mio-tcd/car/00022041.jpg --output results/preprocessing/car-00022041.png
```

## 11/12/2026 — Augmentation cho tập train

- Thêm `preprocess_for_split()` vào `src/preprocessing.py`. Khi dùng để huấn luyện, truyền `split=row["split"]` lấy từ `data/splits.csv`. Hàm resize RGB về 224 × 224 cho cả ba tập và chỉ sinh biến đổi ngẫu nhiên khi `split="train"`. Với baseline cần resize đơn thuần cho mọi tập, tiếp tục gọi `resize_rgb()`.
- Các phép biến đổi train gồm lật ngang với xác suất 50%, xoay tối đa 10° mỗi hướng, scale 0,95–1,05, dịch tối đa 4% theo từng trục, thay đổi tương phản 0,90–1,10 và cộng độ sáng trong khoảng ±18 mức trên thang 0–255. Phép biến đổi hình học dùng phản chiếu để lấp vùng trống ở biên. Ảnh đầu ra vẫn là RGB `uint8` để mô hình chuẩn hóa theo cấu hình riêng.
- Augmentation chạy khi đọc mẫu vào pipeline. Để tái lập chuỗi biến đổi lúc huấn luyện, khởi tạo `rng = np.random.default_rng(42)` một lần và truyền lại cùng bộ sinh qua các lần gọi. Lệnh tạo ảnh minh họa kiểm tra nhãn `train` trong manifest và từ chối ảnh `val` hoặc `test`.
- Đã kiểm tra train có biến đổi và tái lập được với cùng seed. Đầu ra `val` và `test` giống ảnh resize từng pixel và không làm thay đổi trạng thái bộ sinh ngẫu nhiên.

Mỗi hình minh họa dùng một ảnh train MIO-TCD như phần trên, với ảnh trước augmentation và ba biến thể sinh từ seed 42. Các ảnh minh họa dùng cùng giấy phép CC BY-NC-SA 4.0.

| Lớp | ID ảnh gốc | Ảnh minh họa |
| --- | --- | --- |
| Xe máy | `00045294` | [motorcycle-00045294.png](results/augmentation/motorcycle-00045294.png) |
| Ô tô | `00022041` | [car-00022041.png](results/augmentation/car-00022041.png) |
| Xe tải | `00093010` | [truck-00093010.png](results/augmentation/truck-00093010.png) |
| Xe buýt | `00336878` | [bus-00336878.png](results/augmentation/bus-00336878.png) |

```powershell
python src/preprocessing.py data/processed/mio-tcd/car/00022041.jpg --augmentation --seed 42 --output results/augmentation/car-00022041.png
```

## 11/12/2026 — Sơ đồ pipeline cho báo cáo

- Vẽ luồng từ ảnh JPG/PNG qua chuyển RGB, resize 224 × 224, tiền xử lý theo cấu hình, mô hình phân loại và kết quả dự đoán. Ô mô hình ghi các phương án theo kế hoạch của nhóm gồm HOG + SVM, CNN và MobileNetV2. Gaussian Blur và CLAHE là các lựa chọn thí nghiệm.
- Thể hiện hai nhánh phụ của tiền xử lý. Canny xuất ảnh biên minh họa. Tăng cường dữ liệu chỉ áp dụng cho tập train.
- Lưu [bản SVG](reports/figures/vehicle_classification_pipeline.svg) để chỉnh sửa và [bản PNG 3.600 × 1.425 px](reports/figures/vehicle_classification_pipeline.png) để chèn vào báo cáo. Sơ đồ do nhóm xây dựng dựa trên kế hoạch đồ án và module tiền xử lý TV1.

Chú thích hình gợi ý: *Pipeline phân loại bốn loại phương tiện từ ảnh đầu vào.*

## 11/12/2026 — Thống kê phân bố theo lớp và tập

- Đếm trực tiếp từng dòng của [data/splits.csv](data/splits.csv) theo cặp `label` và `split`. Xuất [results/dataset_statistics.csv](results/dataset_statistics.csv) với một dòng mỗi lớp và các cột `label`, `train`, `val`, `test`, `total`.
- Đối chiếu đủ 4.000 đường dẫn ảnh duy nhất. Mỗi lớp có 700 ảnh train, 150 ảnh val và 150 ảnh test. Tổng theo tập lần lượt là 2.800, 600 và 600 ảnh. Số liệu đếm các ảnh trong manifest trước tăng cường dữ liệu.
- Vẽ [biểu đồ cột nhóm](reports/figures/dataset_distribution.png) với số ảnh ghi trên từng cột. Bản PNG 300 dpi dùng để chèn vào báo cáo.

## 11/12/2026 — Viết Chương 3

- Thêm [reports/chapter_3.md](reports/chapter_3.md) mô tả bài toán phân loại bốn lớp, nguồn và giấy phép MIO-TCD, ánh xạ nhãn, quy trình lọc ảnh và cách chia train/val/test với seed 42.
- Chèn sơ đồ pipeline ở Hình 3.1 và biểu đồ phân bố ở Hình 3.2 bằng đường dẫn tương đối. Các bảng trong chương ghi số ảnh ứng viên, kết quả lọc và phân bố cuối cùng. Tài liệu nguồn được trích dẫn theo kiểu IEEE, với số trích dẫn trong phạm vi chương.
- Đo kích thước của 4.000 tệp ảnh đã chọn trước resize. Trung vị chiều rộng là 128 pixel và trung vị chiều cao là 102 pixel. Có 3.442 ảnh có ít nhất một chiều nhỏ hơn 224 pixel.

## 11/12/2026 — Viết phần 1 của Chương 2

- Thêm [reports/chapter_2_part1.md](reports/chapter_2_part1.md) về biểu diễn RGB, nội suy khi resize, Gaussian Blur, CLAHE, Canny và cơ sở của tăng cường dữ liệu. Công thức, tham số và cách áp dụng riêng cho train được đối chiếu với `src/preprocessing.py`.
- Chèn bốn hình tiền xử lý (Hình 2.1–2.4) và bốn hình tăng cường (Hình 2.5–2.8), giữ đường dẫn tương đối đến các ảnh đã tạo. Ghi mã ảnh, nguồn MIO-TCD và giấy phép. Số trích dẫn IEEE được đánh trong phạm vi phần này để ghép với phần còn lại của báo cáo.

## 11/12/2026 — Kiểm tra độ bền vững trên tập test

- Thêm [src/evaluate_robustness.py](src/evaluate_robustness.py). Script đọc đúng 600 mẫu `test` từ `data/splits.csv`. Mỗi kịch bản được tạo độc lập từ ảnh RGB gốc ở kích thước nguồn và xử lý trong bộ nhớ. Bộ sinh nhiễu Gaussian dùng seed 42 theo mặc định, với thứ tự mẫu cố định theo đường dẫn.
- Chạy một lượt ảnh sạch làm mốc và bảy kịch bản biến đổi. Khi có hàm dự đoán, tất cả kịch bản đi qua cùng một hàm để dùng nhất quán resize và chuẩn hóa của mô hình đã huấn luyện. Hàm dự đoán nhận mảng RGB `uint8` kích thước gốc và trả về một trong bốn nhãn `motorcycle`, `car`, `truck`, `bus`.

| Biến đổi | Mức kiểm tra |
| --- | --- |
| Độ sáng | Cộng −35 hoặc +35 mức cường độ, giới hạn về 0–255 |
| Nhiễu Gaussian | Nhiễu cộng với trung bình 0 và độ lệch chuẩn 15 trên mỗi kênh |
| Làm mờ Gaussian | Kernel 7 × 7, độ lệch chuẩn 1,8 |
| Xoay nhẹ | Xoay quanh tâm −10° hoặc +10°, lấp mép bằng phản chiếu |
| Giảm độ phân giải | Giảm một nửa chiều rộng và chiều cao rồi nội suy về kích thước ban đầu |

Chạy từ thư mục gốc để kiểm tra các biến thể ảnh khi chưa có mô hình.

```powershell
python -m src.evaluate_robustness --check-only --seed 42
```

Khi nhóm có hàm dự đoán `predict_rgb` trong `src.predict`, có thể chạy lệnh dưới đây. Thay `src.predict:predict_rgb` bằng đường dẫn hàm thực tế nếu nhóm dùng tên khác.

```powershell
python -m src.evaluate_robustness --predictor src.predict:predict_rgb --seed 42
```

Chế độ có mô hình xuất `results/robustness/metrics.csv` với accuracy, macro-F1 và mức giảm so với ảnh sạch theo điểm phần trăm. Accuracy và macro-F1 nằm trên thang 0–1. Giá trị mức giảm dương nghĩa là điểm thấp hơn mốc ảnh sạch.

Đã chạy `--check-only` trên 600 ảnh cho cả tám điều kiện và đối chiếu SHA-256 của từng tệp ảnh gốc trước và sau. Đã kiểm tra phép tính chỉ số và định dạng CSV bằng một hàm dự đoán thử trong thư mục tạm. Repo hiện chưa có mô hình đã huấn luyện, nên chưa có số liệu độ bền vững của mô hình để đưa vào báo cáo.

### Minh họa các biến thể trên tập test

Tạo bốn bảng ảnh PNG trong `results/robustness/`, mỗi lớp một mẫu lấy từ tập `test` trong `data/splits.csv`. Mỗi bảng đặt ảnh gốc cạnh bảy biến thể. Các phép biến đổi dùng trực tiếp hàm `variants()` trong script đánh giá với cùng tham số, seed nhiễu 42 và thứ tự duyệt như lượt đánh giá đầy đủ. Ảnh minh họa được căn vừa khung theo tỷ lệ ảnh gốc để các ô dễ so sánh.

| Lớp | ID ảnh gốc | Kích thước gốc | Ảnh minh họa |
| --- | --- | --- | --- |
| Xe máy | `00283126` | 155 × 151 | [motorcycle-00283126.png](results/robustness/motorcycle-00283126.png) |
| Ô tô | `00046366` | 277 × 221 | [car-00046366.png](results/robustness/car-00046366.png) |
| Xe tải | `00062044` | 345 × 312 | [truck-00062044.png](results/robustness/truck-00062044.png) |
| Xe buýt | `00498864` | 527 × 425 | [bus-00498864.png](results/robustness/bus-00498864.png) |

Nguồn ảnh là [MIO-TCD Classification](https://tcd.miovision.com/challenge/dataset.html) của [Luo và cộng sự](https://doi.org/10.1109/TIP.2018.2848705). Các hình minh họa được chia sẻ theo [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Đã kiểm tra đủ tám ô trên mỗi bảng ảnh và xác nhận SHA-256 của cả 600 tệp ảnh test gốc khớp trước và sau khi tạo hình.

### Viết mục đánh giá độ bền cho Chương 5

- Thêm [reports/chapter_5_robustness.md](reports/chapter_5_robustness.md) để ghép vào Chương 5. Mục TN06 trình bày thiết lập trên 600 ảnh test, tám kịch bản kể cả ảnh sạch, công thức so sánh accuracy và macro-F1, cùng bốn hình trước/sau đã tạo.
- Để trống toàn bộ ô điểm mô hình và mức giảm. Sau khi TV2 bàn giao mô hình, dùng `results/robustness/metrics.csv` để điền bảng và phân tích các kịch bản có mức giảm lớn.
