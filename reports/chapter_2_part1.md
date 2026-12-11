# Chương 2. Cơ sở lý thuyết tiền xử lý ảnh và tăng cường dữ liệu

## 2.1. Biểu diễn ảnh màu và chuẩn hóa kích thước

Ảnh màu RGB được biểu diễn bằng một lưới pixel kích thước $H \times W$. Mỗi pixel gồm ba thành phần đỏ, lục và lam. Với kiểu `uint8`, mỗi kênh nhận giá trị nguyên từ 0 đến 255. Ảnh màu đọc bằng OpenCV trong đồ án có thứ tự kênh BGR. Hàm `load_rgb()` đổi thứ tự kênh bằng `COLOR_BGR2RGB` để các bước xử lý và hiển thị sử dụng cùng một quy ước. Phép chuyển này hoán đổi kênh đỏ và lam, còn giá trị cường độ của từng thành phần được giữ nguyên [1].

Ảnh MIO-TCD có nhiều kích thước gốc. Hàm `resize_rgb()` đưa mọi ảnh về 224 × 224 pixel. Khi hai chiều đầu vào đều lớn hơn hoặc bằng kích thước đích, module chọn `INTER_AREA`, phương pháp lấy mẫu dựa trên diện tích vùng ảnh nguồn. Khi có ít nhất một chiều cần phóng lớn, module chọn `INTER_LINEAR`, phương pháp nội suy song tuyến tính dựa trên bốn điểm lân cận. Thu nhỏ có thể làm mất các chi tiết nhỏ và việc phóng lớn chỉ ước lượng thêm giá trị pixel từ dữ liệu hiện có. Cách resize trực tiếp về hình vuông cũng có thể làm thay đổi tỷ lệ khung hình [2].

Sau đổi màu và resize, ảnh vẫn là RGB `uint8`. Chuyển đổi miền cường độ cho mô hình, chẳng hạn chia cho 255 để ánh xạ về khoảng $[0,1]$, là một phép chuẩn hóa giá trị riêng với resize. Cấu hình huấn luyện và suy luận cần dùng cùng quy ước kênh màu và phép chuẩn hóa.

## 2.2. Làm mượt, tăng tương phản và phát hiện biên

### 2.2.1. Làm mượt bằng bộ lọc Gaussian

Bộ lọc Gaussian thay mỗi pixel bằng trung bình có trọng số của các pixel lân cận. Trọng số lớn nhất nằm gần tâm và giảm dần theo khoảng cách. Với độ lệch chuẩn $\sigma$ và độ lệch vị trí $(u,v)$ tính từ tâm kernel, trọng số tỉ lệ với hàm

$$
G_\sigma(u,v)=\frac{1}{2\pi\sigma^2}\exp\left(-\frac{u^2+v^2}{2\sigma^2}\right).
$$

Khi rời rạc hóa trên một cửa sổ hữu hạn, các trọng số được chuẩn hóa để có tổng bằng 1. Phép lọc làm giảm dao động cường độ nhanh và có thể làm dịu nhiễu, nhưng cũng làm mềm đường biên và chi tiết nhỏ như đèn, bánh xe hoặc chữ trên thân xe. Module dùng kernel 5 × 5, lọc độc lập trên ba kênh RGB và đặt `sigmaX=0` để OpenCV suy ra độ lệch chuẩn từ kích thước kernel [3].

### 2.2.2. Cân bằng histogram thích nghi có giới hạn tương phản

CLAHE (*Contrast Limited Adaptive Histogram Equalization*) tăng tương phản theo từng vùng ảnh. Thuật toán chia ảnh thành các ô, lập histogram cường độ cho mỗi ô, giới hạn các bin có tần suất vượt ngưỡng và phân phối lại phần dư. Từ histogram đã điều chỉnh, thuật toán xây dựng ánh xạ cường độ dựa trên phân bố tích lũy. Nội suy giữa các ánh xạ của các ô lân cận giảm đường nối nhìn thấy ở ranh giới. Giới hạn histogram giúp hạn chế khuếch đại nhiễu khi tăng tương phản ở vùng có ít biến thiên [4].

Trong module, ảnh RGB được đổi sang CIELAB. CLAHE áp dụng lên thành phần độ sáng $L^*$ với `clipLimit=2.0` và lưới 8 × 8 ô. Hai kênh sắc độ $a^*$ và $b^*$ được giữ khi ghép lại, sau đó ảnh được chuyển về RGB [1], [4]. Cách này cho phép xử lý tương phản theo độ sáng mà không cân bằng histogram độc lập trên từng kênh RGB. Trên ảnh camera giao thông, CLAHE có thể làm rõ các chi tiết trong vùng tối và đồng thời làm nổi vân nền hoặc nhiễu nén.

### 2.2.3. Phát hiện biên Canny

Canny tìm các vị trí có biến thiên cường độ mạnh. Về lý thuyết, bộ phát hiện của Canny dựa trên gradient của ảnh đã làm mượt. Sau khi tính độ lớn và hướng gradient, bước triệt cực đại cục bộ giữ các điểm có gradient cực đại theo hướng vuông góc với biên để làm mảnh đường biên. Bước ngưỡng kép xác định biên mạnh và các ứng viên biên yếu. Cơ chế liên kết biên giữ ứng viên yếu khi chúng nối được với biên mạnh [5], [6].

Để tạo ô minh họa trong báo cáo, hàm `canny_edges()` chuyển ảnh RGB đã resize sang ảnh xám rồi gọi `cv2.Canny()` với ngưỡng thấp 50 và ngưỡng cao 150. Ô Canny không lấy đầu ra của ô Gaussian Blur. Hai ô được tính độc lập từ cùng ảnh RGB đã resize. Ảnh biên đầu ra có một kênh, với pixel biên màu trắng và nền màu đen. Bản đồ này làm rõ một phần đường bao xe, đồng thời có thể giữ lại vạch đường, bóng đổ và họa tiết nền vì các cấu trúc đó cũng tạo gradient mạnh [6].

### 2.2.4. Minh họa tiền xử lý trên ảnh phương tiện

Hình 2.1–2.4 dùng bốn mẫu thuộc tập train của MIO-TCD. Thứ tự từ trái sang phải là ảnh gốc, ảnh RGB đã resize, Gaussian Blur, CLAHE và Canny. Ba kết quả sau resize được tạo riêng để quan sát tác động của từng phép xử lý trên cùng đầu vào.

![Xe máy trước và sau resize, Gaussian Blur, CLAHE và Canny.](../results/preprocessing/motorcycle-00045294.png)

*Hình 2.1. Tiền xử lý ảnh xe máy, mã 00045294.*

![Ô tô trước và sau resize, Gaussian Blur, CLAHE và Canny.](../results/preprocessing/car-00022041.png)

*Hình 2.2. Tiền xử lý ảnh ô tô, mã 00022041.*

![Xe tải trước và sau resize, Gaussian Blur, CLAHE và Canny.](../results/preprocessing/truck-00093010.png)

*Hình 2.3. Tiền xử lý ảnh xe tải, mã 00093010.*

![Xe buýt trước và sau resize, Gaussian Blur, CLAHE và Canny.](../results/preprocessing/bus-00336878.png)

*Hình 2.4. Tiền xử lý ảnh xe buýt, mã 00336878.*

Ví dụ, ô Canny ở Hình 2.2 giữ một phần đường bao ô tô và cả vạch đường. Ở Hình 2.3 và Hình 2.4, ảnh biên chứa thêm nhiều nét từ nền đường và vùng xung quanh xe. Các hình minh họa cho thấy tác động lên pixel. Hiệu quả đối với độ chính xác phân loại cần được đo bằng thực nghiệm.

## 2.3. Tăng cường dữ liệu ảnh

### 2.3.1. Nguyên lý và cấu hình

Tăng cường dữ liệu (*data augmentation*) tạo các phiên bản biến đổi của mẫu huấn luyện trong khi giữ nhãn lớp. Với ảnh phương tiện, lật ngang, xoay nhẹ hoặc thay đổi độ sáng có thể mô phỏng một phần biến thiên do góc quan sát và chiếu sáng. Phép biến đổi cần đủ nhẹ để chiếc xe vẫn nhận diện được. Xoay hoặc dịch quá mạnh có thể đẩy một phần phương tiện ra khỏi ảnh. Tăng tương phản hoặc độ sáng quá mức có thể làm bão hòa pixel và mất chi tiết [7].

Hàm `preprocess_for_split()` trong [module tiền xử lý](../src/preprocessing.py) resize ảnh trước khi tăng cường. Với mẫu train, hàm xét lật ngang, thực hiện một phép biến đổi affine gồm xoay, co giãn đồng đều và dịch, rồi điều chỉnh tương phản và độ sáng. Phép affine dùng nội suy song tuyến tính và phản chiếu pixel ở mép để điền phần ảnh trống [2]. Đầu ra vẫn là RGB `uint8` kích thước 224 × 224.

*Bảng 2.1. Tham số tăng cường dữ liệu cho tập train.*

| Phép biến đổi | Cấu hình |
| --- | --- |
| Lật ngang | Xác suất 50% |
| Xoay quanh tâm | Từ −10° đến +10° |
| Co giãn đồng đều | Hệ số từ 0,95 đến 1,05 |
| Dịch ngang và dọc | Từ −4% đến +4% kích thước theo mỗi trục |
| Thay đổi tương phản | Hệ số từ 0,90 đến 1,10 quanh mức 127,5 |
| Thay đổi độ sáng | Cộng từ −18 đến +18 mức cường độ |

Gọi $p$ là giá trị một kênh sau phép biến đổi hình học, $c$ là hệ số tương phản và $b$ là lượng thay đổi độ sáng. Module tính $p' = c(p-127{,}5) + 127{,}5 + b$, sau đó làm tròn và giới hạn kết quả vào đoạn $[0,255]$. Các tham số liên tục trong bảng được lấy mẫu đều trong từng khoảng. Nhãn phương tiện đi cùng ảnh gốc được giữ cho ảnh biến đổi.

### 2.3.2. Áp dụng theo tập và tái lập ảnh minh họa

Việc chia train/val/test diễn ra trước khi tăng cường dữ liệu. Hàm nhận giá trị `split` từ `splits.csv` và chỉ thực hiện các phép ngẫu nhiên với mẫu `train`. Với `val` hoặc `test`, hàm trả ảnh RGB đã resize để việc chọn cấu hình và đánh giá cuối cùng dựa trên ảnh đánh giá cố định. Vì các biến thể được sinh khi đọc mẫu, số dòng trong `splits.csv` vẫn được tính trên ảnh nguồn.

Khi cần tái lập chuỗi biến đổi lúc huấn luyện, chương trình có thể khởi tạo `np.random.default_rng(42)` một lần và dùng lại cho các lần gọi theo cùng thứ tự mẫu. Hình 2.5–2.8 dùng lại bốn mẫu train ở phần tiền xử lý. Mỗi hình gồm ảnh RGB 224 × 224 trước tăng cường và ba biến thể sinh lần lượt từ bộ sinh khởi tạo với seed 42.

![Ảnh xe máy sau resize và ba biến thể tăng cường.](../results/augmentation/motorcycle-00045294.png)

*Hình 2.5. Tăng cường dữ liệu trên ảnh xe máy, mã 00045294.*

![Ảnh ô tô sau resize và ba biến thể tăng cường.](../results/augmentation/car-00022041.png)

*Hình 2.6. Tăng cường dữ liệu trên ảnh ô tô, mã 00022041.*

![Ảnh xe tải sau resize và ba biến thể tăng cường.](../results/augmentation/truck-00093010.png)

*Hình 2.7. Tăng cường dữ liệu trên ảnh xe tải, mã 00093010.*

![Ảnh xe buýt sau resize và ba biến thể tăng cường.](../results/augmentation/bus-00336878.png)

*Hình 2.8. Tăng cường dữ liệu trên ảnh xe buýt, mã 00336878.*

Trong bốn hình, biến thể thứ ba cho thấy hướng thân xe đảo ngang so với ảnh trước tăng cường. Xoay, dịch và co giãn có thể làm lộ các vùng lấp biên do phản chiếu, như các góc ảnh xe tải ở Hình 2.7. Chi tiết này cần được lưu ý khi lựa chọn biên độ biến đổi cho ảnh phương tiện vốn đã được cắt sát.

**Nguồn Hình 2.1–2.8.** Nhóm tạo các ảnh minh họa từ các mẫu MIO-TCD Classification và chia sẻ theo CC BY-NC-SA 4.0 [8].

## Tài liệu tham khảo của phần này

[1] OpenCV, “Color conversions,” tài liệu OpenCV. [Tài liệu chuyển đổi màu](https://docs.opencv.org/4.x/de/d25/imgproc_color_conversions.html).

[2] OpenCV, “Geometric Image Transformations,” tài liệu OpenCV. [Tài liệu resize và biến đổi affine](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html).

[3] OpenCV, “Image Filtering,” tài liệu OpenCV. [Tài liệu bộ lọc ảnh](https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html).

[4] K. Zuiderveld, “Contrast Limited Adaptive Histogram Equalization,” in *Graphics Gems IV*, P. S. Heckbert, Ed., 1994, pp. 474–485. [DOI 10.1016/B978-0-12-336156-1.50061-6](https://doi.org/10.1016/B978-0-12-336156-1.50061-6).

[5] J. Canny, “A Computational Approach to Edge Detection,” *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. PAMI-8, no. 6, pp. 679–698, Nov. 1986. [DOI 10.1109/TPAMI.1986.4767851](https://doi.org/10.1109/TPAMI.1986.4767851).

[6] OpenCV, “Canny Edge Detection,” tài liệu OpenCV. [Hướng dẫn Canny](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html).

[7] C. Shorten and T. M. Khoshgoftaar, “A survey on Image Data Augmentation for Deep Learning,” *Journal of Big Data*, vol. 6, art. no. 60, 2019. [DOI 10.1186/s40537-019-0197-0](https://doi.org/10.1186/s40537-019-0197-0).

[8] Miovision, “MIO-TCD Dataset,” truy cập ngày 11/12/2026. [Trang phát hành dữ liệu và giấy phép](https://tcd.miovision.com/challenge/dataset.html).
