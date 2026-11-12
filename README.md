# ECG Research & Application Platform (Windows)

## Features
- PTB-XL metadata ingestion.
- Discover SCP rhythm statements using `rhythm == 1` in `scp_statements.csv`.
- Label prevalence and co-occurrence analysis.
- Official fold split: train 1–8, validation 9, test 10; patient overlap check.
- 12-lead signal viewer.
- 1D CNN waveform model and Random Forest feature-based baseline.
- Validation-based per-label threshold selection.
- Per-label and macro/micro evaluation.
- ECG prediction from PTB-XL records or a CSV with 12 columns.

## Folder layout
```text
ECG_Research_Platform/
  app.py
  requirements.txt
  README.md
  src/
    data.py features.py metrics.py models.py predict.py
  data/ptb-xl/       # put downloaded PTB-XL here
  artifacts/         # model checkpoints and metrics are generated here
```

## Install on Windows 10/11
Install 64-bit Python 3.10 or 3.11. In PowerShell, from this folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If activation is blocked:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Download PTB-XL from https://physionet.org/content/ptb-xl/ and extract it. The configured folder must contain:
- `ptbxl_database.csv`
- `scp_statements.csv`
- `records100/` for 100 Hz records and/or `records500/` for 500 Hz records.

Default data path is `data/ptb-xl`. You can change it in the sidebar.

## Start
```powershell
streamlit run app.py
```
Open http://localhost:8501 if the browser does not open automatically.

## Suggested research workflow
1. Dashboard: verify metadata.
2. Dataset analysis: inspect all SCP rhythm codes, descriptions, prevalence and co-occurrence.
3. Decide which codes truly represent the arrhythmia targets in your research question. Do not assume every `rhythm==1` code is a pathological arrhythmia; normal rhythm statements may be included.
4. Inspect representative signals.
5. Train CNN 1D and Random Forest with the same labels and folds.
6. Compare test metrics and inspect per-label errors.
7. Predict only after a model artifact has been trained.

## Important methodological notes
- PTB-XL is a multi-label ECG dataset. Its rhythm flag is a metadata category, not a ready-made arrhythmia-only label set. Review SCP code descriptions, inclusion/exclusion criteria and prevalence before finalizing labels.
- Current pipeline keeps records with at least one rhythm statement. This is a rhythm-statement classification task, not automatically a general arrhythmia-vs-normal screening task. If the latter is intended, explicitly construct appropriate negative/control labels.
- Patient-level split uses the official strat_fold; all preprocessing statistics for CNN are estimated from the training subset only.
- Thresholds are selected on validation; test is reserved for final evaluation.
- RF features are simple signal statistics/spectral summaries and peak counts, not clinically validated P-wave/QRS/R-peak delineation.
- AUPRC column is average precision, a common summary of the precision-recall curve.
- This is a research prototype, not a medical device or diagnostic tool. No external validation is implemented.
- Training all records may take considerable time. Start with a small training-record limit to test the pipeline.


## Cài đặt với Python 3.15 trên Windows

Dự án có thể chạy trên Python 3.15.2. Trong PowerShell Terminal tại thư mục dự án, chạy lần lượt:

```powershell
& "$env:USERPROFILE\.local\bin\uv.exe" venv --python 3.15 .venv
& "$env:USERPROFILE\.local\bin\uv.exe" pip install --python .venv\Scripts\python.exe -r requirements.txt
& .\.venv\Scripts\python.exe -m streamlit run app.py
```

Nếu lệnh `uv.exe` không tìm thấy, cài `uv` hoặc dùng `py -3.15 -m venv .venv`, sau đó ` .\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

## Hiển thị kết quả huấn luyện ngay trên trang Model training

Sau khi chạy phiên bản đã cập nhật, trang **Model training** sẽ hiển thị kết quả ngay bên dưới hai nút huấn luyện:

- CNN 1D: Train Loss và Validation Loss theo từng epoch.
- CNN 1D và Random Forest: Macro/Micro F1, Precision, Recall, Hamming loss; biểu đồ Precision/Recall/F1/Specificity theo từng nhãn; biểu đồ TP/FP/TN/FN và bảng chỉ số chi tiết.
- Random Forest: 15 đặc trưng có feature importance trung bình cao nhất giữa các bộ phân loại nhị phân.

Các biểu đồ được dựng từ tệp kết quả thực tế lưu trong `artifacts`. Random Forest không có epoch như CNN nên không có đường cong loss theo epoch. Các chỉ số trong phần này được tính trên test fold theo logic hiện có của dự án; chỉ sử dụng làm kết quả nghiên cứu sau khi bộ nhãn rhythm đã được rà soát, dữ liệu/split đã được xác minh và quy trình thực nghiệm được kiểm tra.
