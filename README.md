# ECG Research Platform

Nền tảng web phục vụ nghiên cứu và học tập về xử lý tín hiệu điện tâm đồ (ECG), phân tích dữ liệu PTB-XL và thử nghiệm mô hình học máy/học sâu cho bài toán phân loại đa nhãn.

> **Lưu ý học thuật:** Cấu hình nhãn hiện tại gồm `NORM`, `MI`, `STTC`, `CD`, `HYP`. Đây là các nhóm chẩn đoán/biểu hiện ECG theo mã SCP, **không phải bộ nhãn chuyên biệt cho các loại rối loạn nhịp tim**. Nếu mục tiêu nghiên cứu là phân loại rhythm/arrhythmia, cần xác định và xây dựng lại bộ nhãn phù hợp trước khi huấn luyện và báo cáo kết quả.

## Chức năng
- Tổng quan và thống kê dữ liệu.
- Phân tích phân bố nhãn và chia tập train/validation/test.
- Quan sát tín hiệu ECG 12 chuyển đạo.
- Tiền xử lý tín hiệu với bộ lọc Butterworth thông dải và Notch tùy chọn.
- Khu vực thử nghiệm mô hình CNN 1D và Random Forest.
- Khu vực đánh giá và dự đoán theo các chức năng được triển khai trong mã nguồn.

## Cấu trúc thư mục

```text
ECG_Research_Platform/
├── app.py
├── src/
│   ├── data.py
│   ├── signal.py
│   ├── features.py
│   ├── models.py
│   ├── predict.py
│   └── metrics.py
├── data/                  # Không đưa dữ liệu PTB-XL lên GitHub
├── artifacts/              # Kết quả/mô hình sinh ra khi chạy (không commit mặc định)
├── docs/
│   └── Ban_mo_ta_san_pham.docx
├── requirements.txt
├── .gitignore
└── README.md
```

## Yêu cầu
- Python 3.10+ (nên dùng phiên bản tương thích với các thư viện trong `requirements.txt`).
- Bộ dữ liệu PTB-XL tải riêng từ nguồn chính thức và đặt theo cấu trúc mà `src/data.py` yêu cầu.
- Các thư viện Python trong `requirements.txt`.

## Cài đặt trên Windows

Mở PowerShell tại thư mục dự án:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Đặt các tệp metadata và thư mục bản ghi PTB-XL vào `data/` theo cấu trúc:

```text
data/
├── ptbxl_database.csv
├── scp_statements.csv
├── records100/
└── records500/
```

Sau đó chạy:

```powershell
streamlit run app.py
```

Mở địa chỉ Streamlit hiển thị trong terminal (thường là `http://localhost:8501`).

## Dữ liệu và quyền sử dụng
Không commit dữ liệu ECG gốc, metadata có thể đi kèm dữ liệu nghiên cứu, hoặc tệp dung lượng lớn lên repository. Hãy tải PTB-XL từ nguồn chính thức, đọc và tuân thủ giấy phép/điều kiện sử dụng của bộ dữ liệu. Repository chỉ nên chứa mã nguồn, tài liệu, cấu hình và dữ liệu minh họa nhỏ được phép chia sẻ.

## Trạng thái kiểm chứng hiện tại
- Đã đọc metadata PTB-XL và tạo được ma trận nhãn 5 lớp theo cấu hình hiện tại.
- Đã chia dữ liệu theo `strat_fold`: fold 1–8 train, fold 9 validation, fold 10 test; đã kiểm tra không giao nhau `patient_id` giữa các tập.
- Đã đọc thành công một bản ghi ECG 12 chuyển đạo ở 100 Hz, dạng `(1000, 12)`.
- Ứng dụng Streamlit đã khởi chạy thành công trong lần kiểm tra trước.
- Chưa có số liệu hiệu năng mô hình cuối cùng được xác nhận trong tài liệu hiện tại. Không diễn giải các chức năng giao diện là bằng chứng mô hình đã được đánh giá lâm sàng.

## Giới hạn an toàn
Đây là nguyên mẫu phục vụ nghiên cứu và học tập, không phải thiết bị y tế được chứng nhận. Không sử dụng kết quả để tự chẩn đoán hoặc quyết định điều trị.

## Tài liệu
Xem [`docs/Ban_mo_ta_san_pham.docx`](docs/Ban_mo_ta_san_pham.docx) để biết mô tả sản phẩm chi tiết.
