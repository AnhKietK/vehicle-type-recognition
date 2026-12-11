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
