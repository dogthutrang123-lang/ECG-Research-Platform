
import json
import sys
from pathlib import Path

from src.data import (
    load_metadata,
    build_table,
    split_table,
    read_ecg,
    DIAGNOSTIC_LABELS,
    RHYTHM_LABELS,
)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ============================================================
# 1. PROJECT PATH AND IMPORTS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.data import (
    load_metadata,
    build_table,
    split_table,
    read_ecg,
    DIAGNOSTIC_LABELS,
    RHYTHM_LABELS,
)
from src.signal import filter_ecg
from src.models import train_cnn, train_rf
from src.predict import load_model, predict

# ============================================================
# 2. STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ECG Research Platform",
    page_icon="🫀",
    layout="wide",
)

st.title("🫀 ECG Research & Application Platform")
st.caption("PTB-XL · Diagnostic and rhythm classification · Research prototype")

DEFAULT_DATA_PATH = str(PROJECT_DIR / "data")
ART = PROJECT_DIR / "artifacts"
ART.mkdir(parents=True, exist_ok=True)

# ============================================================
# 3. SIDEBAR CONFIGURATION
# ============================================================

with st.sidebar:
    st.header("Configuration")

    root = st.text_input(
        "PTB-XL folder",
        value=DEFAULT_DATA_PATH,
        help="Thư mục chứa ptbxl_database.csv, scp_statements.csv, records100 và records500.",
    )

    task_mode_label = st.selectbox(
        "Classification task",
        ["Diagnostic", "Rhythm"],
        index=0,
        help="Diagnostic: 5 nhóm chẩn đoán. Rhythm: 12 mã nhịp tim của PTB-XL.",
    )

    task_mode = task_mode_label.lower()
    labels = DIAGNOSTIC_LABELS if task_mode == "diagnostic" else RHYTHM_LABELS

    page = st.radio(
        "Modules",
        [
            "Dashboard",
            "Dataset analysis",
            "ECG signal viewer",
            "Model training",
            "Evaluation",
            "ECG prediction",
            "Methodology",
        ],
    )

# ============================================================
# 4. DATA LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def metadata(path):
    return load_metadata(path)


@st.cache_data(show_spinner=False)
def build_dataset(path, mode):
    db, scp = metadata(path)
    df = build_table(db, scp, mode=mode)
    return db, scp, df


def data():
    try:
        db, scp, df = build_dataset(root, task_mode)

        if df.empty:
            st.error(
                f"Không tìm thấy ECG có nhãn thuộc chế độ {task_mode_label}."
            )
            st.stop()

        return db, scp, df, labels

    except Exception as exc:
        st.error(f"Không thể tải dữ liệu: {exc}")
        st.info(
            "Kiểm tra thư mục dữ liệu phải chứa "
            "ptbxl_database.csv, scp_statements.csv, records100 và records500."
        )
        st.stop()


def get_label_descriptions(scp, active_labels):
    diagnostic_desc = {
        "NORM": "Normal ECG",
        "MI": "Myocardial infarction",
        "STTC": "ST/T change",
        "CD": "Conduction disturbance",
        "HYP": "Hypertrophy",
    }

    rhythm_desc = {
        "SR": "Sinus rhythm",
        "AFIB": "Atrial fibrillation",
        "STACH": "Sinus tachycardia",
        "SARRH": "Sinus arrhythmia",
        "SBRAD": "Sinus bradycardia",
        "PACE": "Pacemaker rhythm",
        "SVARR": "Supraventricular arrhythmia",
        "BIGU": "Bigeminal pattern",
        "AFLT": "Atrial flutter",
        "SVTAC": "Supraventricular tachycardia",
        "PSVT": "Paroxysmal supraventricular tachycardia",
        "TRIGU": "Trigeminal pattern",
    }

    mapping = diagnostic_desc if task_mode == "diagnostic" else rhythm_desc
    return [mapping.get(label, label) for label in active_labels]


# ============================================================
# 5. EXPERIMENT RESULT VISUALIZATION
# ============================================================

def show_experiment(folder):
    folder = Path(folder)
    st.markdown(f"### Experiment: `{folder.name}`")

    metrics_file = folder / "metrics.json"
    per_file = folder / "per_label_metrics.csv"

    if not metrics_file.exists():
        st.warning("Thư mục này chưa có metrics.json.")
        return

    summary = json.loads(metrics_file.read_text(encoding="utf-8"))

    metric_keys = [
        ("macro_f1", "Macro F1"),
        ("micro_f1", "Micro F1"),
        ("macro_precision", "Macro Precision"),
        ("macro_recall", "Macro Recall"),
        ("hamming_loss", "Hamming Loss"),
    ]

    cols = st.columns(len(metric_keys))
    for col, (key, title) in zip(cols, metric_keys):
        value = summary.get(key)
        if value is not None:
            col.metric(title, f"{value:.4f}")

    history_file = folder / "training_history.json"
    if history_file.exists():
        try:
            hist = pd.DataFrame(
                json.loads(history_file.read_text(encoding="utf-8"))
            )
            required = {"epoch", "train_loss", "val_loss"}
            if not hist.empty and required.issubset(hist.columns):
                st.markdown("#### Training and validation loss")
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=hist["epoch"], y=hist["train_loss"],
                    mode="lines+markers", name="Train Loss"
                ))
                fig.add_trace(go.Scatter(
                    x=hist["epoch"], y=hist["val_loss"],
                    mode="lines+markers", name="Validation Loss"
                ))
                fig.update_layout(
                    xaxis_title="Epoch",
                    yaxis_title="BCE Loss",
                    height=360,
                    legend=dict(orientation="h"),
                )
                st.plotly_chart(fig, use_container_width=True)
        except Exception as exc:
            st.warning(f"Không đọc được training history: {exc}")

    if not per_file.exists():
        st.warning("Chưa có per_label_metrics.csv.")
        return

    per = pd.read_csv(per_file)

    st.markdown("#### Metrics by label")
    metric_cols = [
        col for col in ["precision", "recall", "f1", "specificity", "auroc", "auprc"]
        if col in per.columns
    ]

    if "label" in per.columns and metric_cols:
        chart = per.melt(
            id_vars="label",
            value_vars=metric_cols,
            var_name="Metric",
            value_name="Score",
        )
        fig = go.Figure()
        for metric in metric_cols:
            part = chart[chart["Metric"] == metric]
            fig.add_trace(go.Bar(
                x=part["label"], y=part["Score"], name=metric.upper()
            ))
        fig.update_layout(
            barmode="group",
            yaxis=dict(title="Score", range=[0, 1]),
            height=400,
            legend=dict(orientation="h"),
        )
        st.plotly_chart(fig, use_container_width=True)

    confusion_cols = [
        col for col in ["tp", "fp", "tn", "fn"] if col in per.columns
    ]
    if "label" in per.columns and confusion_cols:
        st.markdown("#### Binary classification statistics")
        fig = go.Figure()
        for col in confusion_cols:
            fig.add_trace(go.Bar(
                x=per["label"], y=per[col], name=col.upper()
            ))
        fig.update_layout(
            barmode="group",
            yaxis_title="Number of records",
            height=360,
            legend=dict(orientation="h"),
        )
        st.plotly_chart(fig, use_container_width=True)

    fi_file = folder / "feature_importance.csv"
    if fi_file.exists():
        fi = pd.read_csv(fi_file)
        if {"feature", "importance"}.issubset(fi.columns):
            fi = fi.nlargest(15, "importance").sort_values("importance")
            st.markdown("#### Top 15 Random Forest features")
            fig = go.Figure(go.Bar(
                x=fi["importance"], y=fi["feature"], orientation="h"
            ))
            fig.update_layout(xaxis_title="Feature importance", height=480)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Detailed metrics")
    st.dataframe(per, use_container_width=True)
    st.download_button(
        "Download per-label metrics CSV",
        per_file.read_bytes(),
        file_name=f"{folder.name}_metrics.csv",
        key=f"download_metrics_{folder.name}",
    )



def list_experiments(require_model=False):
    found = []

    for folder in ART.iterdir():
        if not folder.is_dir():
            continue

        labels_file = folder / "per_label_metrics.csv"

        if not labels_file.exists():
            continue

        try:
            experiment_labels = set(
                pd.read_csv(labels_file)["label"]
                .dropna()
                .astype(str)
            )
        except Exception:
            continue

        if not experiment_labels:
            continue

        if not experiment_labels.issubset(set(labels)):
            continue

        if require_model:
            has_model = (
                (folder / "model.pt").exists()
                or (folder / "model.pkl").exists()
            )
            if has_model:
                found.append(folder)

        elif (folder / "metrics.json").exists():
            found.append(folder)

    return sorted(
        found,
        key=lambda p: p.stat().st_mtime,
        reverse=True
    )



# ============================================================
# 6. DASHBOARD
# ============================================================

if page == "Dashboard":
    st.subheader("Research Dashboard")
    st.markdown(
        "Dataset → Label mapping → Signal processing → "
        "Model training → Evaluation → ECG prediction."
    )

    db, scp, df, active_labels = data()

    cols = st.columns(4)
    cols[0].metric("Total ECG records", f"{len(db):,}")
    cols[1].metric("Patients", f"{db['patient_id'].nunique():,}")
    cols[2].metric("Records with selected labels", f"{len(df):,}")
    cols[3].metric("Number of labels", len(active_labels))

    st.write(f"**Classification task:** {task_mode_label}")
    st.write("**Target labels:** " + " · ".join(active_labels))
    st.write("**Official split:** Train folds 1–8 · Validation fold 9 · Test fold 10.")

    if task_mode == "diagnostic":
        st.info(
            "Chế độ Diagnostic phân loại 5 nhóm chẩn đoán ECG "
            "(NORM, MI, STTC, CD, HYP), không phải 5 loại rối loạn nhịp."
        )
    else:
        st.warning(
            "Chế độ Rhythm sử dụng 12 mã rhythm của PTB-XL. "
            "Phân bố nhãn rất mất cân bằng; các nhãn hiếm cần được đánh giá "
            "thận trọng và không nên chỉ dựa vào Accuracy."
        )

    counts = {
        label: sum(label in record_labels for record_labels in df["_labels"])
        for label in active_labels
    }
    count_df = pd.DataFrame({
        "Label": list(counts.keys()),
        "Positive ECG": list(counts.values()),
    })
    st.markdown("#### Label distribution")
    st.dataframe(count_df, use_container_width=True)
    fig = go.Figure(go.Bar(x=count_df["Label"], y=count_df["Positive ECG"]))
    fig.update_layout(yaxis_title="Positive ECG records", height=350)
    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# 7. DATASET ANALYSIS
# ============================================================

elif page == "Dataset analysis":
    st.subheader("Dataset Analysis")
    db, scp, df, active_labels = data()

    descriptions = get_label_descriptions(scp, active_labels)
    label_table = pd.DataFrame({
        "Label": active_labels,
        "Description": descriptions,
    })

    st.markdown(f"#### Target {task_mode_label.lower()} labels")
    st.dataframe(label_table, use_container_width=True)

    chosen = st.multiselect(
        "Select labels for analysis",
        active_labels,
        default=active_labels,
    )

    if chosen:
        y = np.asarray([
            [int(label in record_labels) for label in chosen]
            for record_labels in df["_labels"]
        ], dtype=np.int32)

        positive = y.sum(axis=0)
        negative = len(y) - positive
        prevalence = positive / max(len(y), 1)

        summary = pd.DataFrame({
            "label": chosen,
            "positive": positive,
            "negative": negative,
            "prevalence": prevalence,
        })
        summary["imbalance_ratio"] = (
            summary["negative"] / summary["positive"].clip(lower=1)
        )

        st.markdown("#### Label distribution")
        st.dataframe(summary, use_container_width=True)

        fig = go.Figure(go.Bar(x=summary["label"], y=summary["positive"]))
        fig.update_layout(
            title="Positive records by label",
            yaxis_title="Number of records",
            height=350,
        )
        st.plotly_chart(fig, use_container_width=True)

        co = pd.DataFrame(y.T @ y, index=chosen, columns=chosen)
        st.markdown("#### Nhãn xuất hiện đồng thời")
        st.caption(
            "Mỗi ô biểu diễn số bản ghi ECG đồng thời mang hai nhãn tương ứng. "
            "Đường chéo chính là tổng số ECG của từng nhãn."
        )
        fig = go.Figure(data=go.Heatmap(
            z=co.values,
            x=chosen,
            y=chosen,
            colorscale="Blues",
            colorbar=dict(title="Số ECG"),
            text=co.values,
            texttemplate="%{text}",
            hovertemplate=(
                "Nhãn X: %{x}<br>Nhãn Y: %{y}<br>"
                "Số ECG: %{z}<extra></extra>"
            ),
        ))
        fig.update_layout(
            title="Ma trận đồng xuất hiện nhãn",
            xaxis_title="Nhãn",
            yaxis_title="Nhãn",
            height=500,
            margin=dict(l=80, r=40, t=70, b=70),
        )
        st.plotly_chart(fig, use_container_width=True)

        cardinality = y.sum(axis=1)
        st.markdown("#### Label cardinality")
        card_df = pd.Series(cardinality).value_counts().sort_index()
        card_df.index.name = "Number of labels per ECG"
        st.bar_chart(card_df)

    st.markdown("#### Patient-level data split")
    sp = split_table(df)

    split_summary = pd.DataFrame({
        "Split": ["Train", "Validation", "Test"],
        "Records": [len(sp[key]) for key in ["train", "val", "test"]],
        "Patients": [
            sp[key]["patient_id"].nunique()
            for key in ["train", "val", "test"]
        ],
    })
    st.dataframe(split_summary, use_container_width=True)
    st.success("Đã kiểm tra không trùng patient_id giữa ba tập.")

    with st.expander("Label counts by split"):
        rows = []
        for split_name, split_df in sp.items():
            for label in active_labels:
                count = sum(label in values for values in split_df["_labels"])
                rows.append({
                    "split": split_name,
                    "label": label,
                    "positive_records": count,
                })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)


# ============================================================
# 8. ECG SIGNAL VIEWER
# ============================================================

elif page == "ECG signal viewer":
    st.subheader("12-lead ECG Viewer")
    db, scp, df, _ = data()

    fs = st.selectbox("Sampling rate", [100, 500])
    idx = st.number_input(
        "Record row",
        min_value=0,
        max_value=max(0, len(df) - 1),
        value=0,
        step=1,
    )

    if st.button("Load ECG"):
        try:
            signal, rate = read_ecg(df.iloc[int(idx)], root, fs)
            st.session_state["ecg_signal"] = signal
            st.session_state["ecg_fs"] = rate
            st.session_state["ecg_record"] = int(df.iloc[int(idx)].ecg_id)
            st.success("ECG loaded successfully.")
        except Exception as exc:
            st.error(str(exc))

    if "ecg_signal" in st.session_state:
        signal = st.session_state["ecg_signal"]
        rate = st.session_state["ecg_fs"]
        lead_names = [
            "I", "II", "III", "aVR", "aVL", "aVF",
            "V1", "V2", "V3", "V4", "V5", "V6",
        ]
        time_axis = np.arange(len(signal)) / rate

        fig = go.Figure()
        for col, lead in enumerate(lead_names):
            fig.add_trace(go.Scatter(
                x=time_axis,
                y=signal[:, col] + col * 2,
                mode="lines",
                name=lead,
            ))
        fig.update_layout(
            height=680,
            title=f"ECG {st.session_state['ecg_record']} · Display offset applied",
            xaxis_title="Time (s)",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Tín hiệu được cộng offset theo chuyển đạo chỉ để hiển thị; "
            "dữ liệu gốc không bị thay đổi."
        )

        st.markdown("#### Digital Signal Filtering")
        nyquist = rate / 2
        low = st.number_input(
            "Bandpass low cutoff (Hz)",
            min_value=0.1,
            max_value=float(nyquist - 1),
            value=0.5,
            step=0.1,
        )
        default_high = min(45.0, float(nyquist - 0.1))
        high = st.number_input(
            "Bandpass high cutoff (Hz)",
            min_value=float(low + 0.1),
            max_value=float(nyquist - 0.1),
            value=float(max(low + 0.1, default_high)),
            step=1.0,
        )
        use_notch = st.checkbox("Apply power-line notch")
        notch = st.selectbox(
            "Notch frequency",
            [50, 60],
            disabled=not use_notch,
        )

        if use_notch and notch >= nyquist:
            st.warning(
                f"Không thể lọc Notch {notch} Hz với dữ liệu {rate} Hz "
                f"vì Nyquist = {nyquist} Hz."
            )

        if st.button("Filter and compare"):
            try:
                filtered = filter_ecg(
                    signal,
                    rate,
                    low,
                    high,
                    notch if use_notch and notch < nyquist else None,
                )
                fig_filtered = go.Figure()
                for col, lead in enumerate(lead_names):
                    fig_filtered.add_trace(go.Scatter(
                        x=time_axis,
                        y=filtered[:, col] + col * 2,
                        mode="lines",
                        name=lead,
                    ))
                fig_filtered.update_layout(
                    height=680,
                    title="Filtered ECG",
                    xaxis_title="Time (s)",
                )
                st.plotly_chart(fig_filtered, use_container_width=True)
                st.caption(
                    "Sử dụng zero-phase forward-backward filtering. "
                    "Cần đánh giá ảnh hưởng của bộ lọc lên hình thái P-QRS-T."
                )
            except Exception as exc:
                st.exception(exc)


# ============================================================
# 9. MODEL TRAINING
# ============================================================

elif page == "Model training":
    st.subheader("Train and Compare Models")
    db, scp, df, active_labels = data()

    st.write(f"**Task:** {task_mode_label}")
    st.write(f"**Available labels:** {', '.join(active_labels)}")

    selected = st.multiselect(
        "Select labels for training",
        active_labels,
        default=active_labels,
    )

    fs = st.selectbox("Signal sampling rate", [100, 500])
    limit = st.number_input(
        "Max train records (0 = all)",
        min_value=0,
        value=1000,
        step=500,
    )
    epochs = st.slider("CNN epochs", 1, 50, 10)
    batch = st.selectbox("Batch size", [16, 32, 64], index=1)

    c1, c2 = st.columns(2)

    if c1.button("Train 1D CNN", disabled=not selected):
        with st.spinner("Training CNN 1D and evaluating..."):
            try:
                experiment = train_cnn(
                    df, root, selected, fs,
                    int(limit), epochs, batch,
                    task_mode=task_mode
               )
                st.session_state["last_training_experiment"] = str(experiment)
                st.success(f"Training completed: {experiment}")
            except Exception as exc:
                st.exception(exc)

    if c2.button("Train Random Forest", disabled=not selected):
        with st.spinner("Extracting features and training Random Forest..."):
            try:
                experiment = train_rf(
                    df, root, selected, fs, int(limit),
                    task_mode=task_mode
                )
                st.session_state["last_training_experiment"] = str(experiment)
                st.success(f"Training completed: {experiment}")
            except Exception as exc:
                st.exception(exc)

    st.caption(
        "Nên bắt đầu với giới hạn dữ liệu nhỏ để kiểm tra pipeline. "
        "Với Rhythm, cần đặc biệt chú ý mất cân bằng nhãn và số mẫu dương rất thấp."
    )

    st.divider()
    st.subheader("Training and Evaluation Results")
    experiments = list_experiments()

    if experiments:
        last = st.session_state.get("last_training_experiment")
        default_idx = next(
            (i for i, folder in enumerate(experiments) if str(folder) == last),
            0,
        )
        selected_exp = st.selectbox(
            "Select experiment",
            experiments,
            index=default_idx,
            format_func=lambda folder: folder.name,
            key=f"training_result_selector_{last}",        )
        show_experiment(selected_exp)
    else:
        st.info("Chưa có kết quả huấn luyện.")


# ============================================================
# 10. EVALUATION
# ============================================================

elif page == "Evaluation":
    st.subheader("Đánh giá mô hình")
    st.caption(
        "Đánh giá dựa trên các kết quả đã được lưu trong artifacts. "
        "Các chỉ số tổng hợp không thay thế việc kiểm tra từng nhãn."
    )
    experiments = list_experiments()

    if not experiments:
        st.info("Chưa có kết quả. Hãy huấn luyện mô hình trước.")
    else:
        selected_exp = st.selectbox(
            "Chọn thí nghiệm",
            experiments,
            format_func=lambda folder: folder.name,
            key="evaluation_experiment_selector",
        )
        metrics_path = selected_exp / "metrics.json"
        per_path = selected_exp / "per_label_metrics.csv"

        if metrics_path.exists():
            try:
                summary = json.loads(metrics_path.read_text(encoding="utf-8"))
            except Exception as exc:
                summary = {}
                st.error(f"Không đọc được metrics.json: {exc}")

            overview_keys = [
                ("macro_f1", "Macro F1"),
                ("micro_f1", "Micro F1"),
                ("macro_precision", "Macro Precision"),
                ("macro_recall", "Macro Recall"),
                ("hamming_loss", "Hamming Loss"),
            ]
            available = [(key, label) for key, label in overview_keys if isinstance(summary.get(key), (int, float))]
            if available:
                cols = st.columns(len(available))
                for col, (key, label) in zip(cols, available):
                    col.metric(label, f"{summary[key]:.4f}")
            st.caption(f"Thư mục kết quả: {selected_exp}")

        if not per_path.exists():
            st.warning(
                "Thí nghiệm chưa có per_label_metrics.csv. Chưa thể hiển thị "
                "đánh giá chi tiết theo từng nhãn."
            )
        else:
            per = pd.read_csv(per_path)
            st.markdown("### 1. Hiệu năng theo từng nhãn")
            score_cols = [c for c in ["precision", "recall", "f1", "specificity", "auroc", "auprc"] if c in per.columns]
            if "label" in per.columns and score_cols:
                st.dataframe(per[["label"] + score_cols], use_container_width=True)
                metric_choice = st.selectbox(
                    "Chỉ số cần so sánh giữa các nhãn",
                    score_cols,
                    index=score_cols.index("f1") if "f1" in score_cols else 0,
                )
                fig = go.Figure(go.Bar(
                    x=per["label"], y=per[metric_choice],
                    text=per[metric_choice].round(3), textposition="outside",
                ))
                fig.update_layout(
                    title=f"{metric_choice.upper()} theo nhãn",
                    yaxis_title="Score", yaxis=dict(range=[0, 1]), height=400,
                )
                st.plotly_chart(fig, use_container_width=True)

            confusion_cols = [c for c in ["tp", "fp", "tn", "fn"] if c in per.columns]
            if "label" in per.columns and len(confusion_cols) == 4:
                st.markdown("### 2. Phân tích TP, FP, TN, FN")
                st.caption(
                    "TP: dự đoán dương đúng; FP: báo động dương tính giả; "
                    "TN: dự đoán âm đúng; FN: bỏ sót mẫu dương."
                )
                cm_metric = st.selectbox(
                    "Chọn thành phần ma trận nhầm lẫn",
                    confusion_cols,
                    format_func=lambda x: {"tp": "True Positive", "fp": "False Positive", "tn": "True Negative", "fn": "False Negative"}[x],
                )
                fig = go.Figure(go.Bar(
                    x=per["label"], y=per[cm_metric],
                    text=per[cm_metric], textposition="outside",
                ))
                fig.update_layout(
                    title=f"{cm_metric.upper()} theo nhãn",
                    yaxis_title="Số bản ghi ECG", height=380,
                )
                st.plotly_chart(fig, use_container_width=True)

                matrix_rows = []
                for _, row in per.iterrows():
                    matrix_rows.append([row["tn"], row["fp"]])
                    matrix_rows.append([row["fn"], row["tp"]])
                labels_for_matrix = [
                    f"{label} · Actual Negative" if i % 2 == 0 else f"{label} · Actual Positive"
                    for label in per["label"] for i in range(2)
                ]
                st.dataframe(pd.DataFrame({
                    "Label / actual class": labels_for_matrix,
                    "Predicted Negative": [r[0] for r in matrix_rows],
                    "Predicted Positive": [r[1] for r in matrix_rows],
                }), use_container_width=True)

            st.markdown("### 3. ROC Curve và Precision–Recall Curve")
            prediction_path = selected_exp / "test_predictions.npz"
            if prediction_path.exists():
                try:
                    from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score, roc_auc_score
                    with np.load(prediction_path) as saved:
                        y_true = np.asarray(saved["y_true"], dtype=np.int32)
                        y_score = np.asarray(saved["probabilities"], dtype=float)
                    if y_true.ndim != 2 or y_score.shape != y_true.shape:
                        raise ValueError("Kích thước y_true và probabilities không khớp.")
                    if y_true.shape[1] != len(per):
                        raise ValueError("Số nhãn trong file dự đoán không khớp bảng metrics.")

                    supports = y_true.sum(axis=0)
                    negatives = y_true.shape[0] - supports
                    per = per.copy()
                    per["support"] = supports
                    per["prevalence"] = supports / max(1, y_true.shape[0])
                    curve_labels = per["label"].astype(str).tolist()

                    chosen_curve_labels = st.multiselect(
                        "Chọn nhãn hiển thị trên đường cong",
                        curve_labels,
                        default=curve_labels,
                        key=f"curve_labels_{selected_exp.name}_all",
                    )

                    curve_type = st.radio(
                        "Loại đường cong",
                        ["Precision–Recall", "ROC"],
                        horizontal=True,
                        key=f"curve_type_{selected_exp.name}",
                    )

                    fig_curve = go.Figure()
                    plotted_count = 0
                    skipped_labels = []

                    for label in chosen_curve_labels:
                        j = curve_labels.index(label)

                        positives = int(y_true[:, j].sum())
                        negatives = int(len(y_true) - positives)

                        if positives == 0 or negatives == 0:
                            skipped_labels.append(
                                f"{label} (positive={positives}, negative={negatives})"
                            )
                            continue

                        if curve_type == "ROC":
                            xx, yy, _ = roc_curve(
                                y_true[:, j], y_score[:, j]
                            )
                            score = roc_auc_score(
                                y_true[:, j], y_score[:, j]
                            )

                            fig_curve.add_trace(
                                go.Scatter(
                                    x=xx,
                                    y=yy,
                                    mode="lines",
                                    name=f"{label} (AUROC={score:.3f})"
                                )
                            )
                        else:
                            pp, rr, _ = precision_recall_curve(
                                y_true[:, j], y_score[:, j]
                            )
                            score = average_precision_score(
                                y_true[:, j], y_score[:, j]
                            )

                            fig_curve.add_trace(
                                go.Scatter(
                                    x=rr,
                                    y=pp,
                                    mode="lines",
                                    name=f"{label} (AP={score:.3f})"
                                )
                            )

                        plotted_count += 1

                    if curve_type == "ROC":
                        fig_curve.add_trace(
                            go.Scatter(
                                x=[0, 1],
                                y=[0, 1],
                                mode="lines",
                                line=dict(dash="dash"),
                                name="Random baseline"
                            )
                        )
                        fig_curve.update_layout(
                            xaxis_title="False Positive Rate",
                            yaxis_title="True Positive Rate",
                            yaxis=dict(range=[0, 1])
                        )
                    else:
                        fig_curve.update_layout(
                            xaxis_title="Recall",
                            yaxis_title="Precision",
                            yaxis=dict(range=[0, 1])
                        )

                    fig_curve.update_layout(
                        title=f"{curve_type} theo từng nhãn – Test set",
                        height=480
                    )

                    if plotted_count > 0:
                        st.plotly_chart(fig_curve, use_container_width=True)
                    else:
                        st.info(
                            "Không có nhãn nào được chọn có đủ cả lớp dương và lớp âm "
                            "trong Test set. Không thể dựng đường cong."
                        )

                    if skipped_labels:
                        st.info(
                            "Đã bỏ qua các nhãn không đủ hai lớp: "
                            + "; ".join(skipped_labels)
                            + ". Đây là giới hạn phân bố dữ liệu Test, "
                              "không phải lỗi vẽ biểu đồ."
                        )

                    st.caption("Các đường cong được tính từ xác suất dự đoán lưu trên Test set; không dùng để tối ưu ngưỡng.")

                    st.markdown("### 4. Kiểm tra chất lượng đánh giá")
                    low_support = per[per["support"] < 20]
                    if not low_support.empty:
                        st.warning(
                            "Một số nhãn có dưới 20 mẫu dương trong tập test: "
                            + ", ".join(low_support["label"].astype(str))
                            + ". Các chỉ số của những nhãn này có độ bất định cao."
                        )
                    st.dataframe(per[[c for c in ["label", "support", "prevalence"] if c in per.columns]], use_container_width=True)
                except Exception as exc:
                    st.error(f"Không thể dựng đường cong từ test_predictions.npz: {exc}")
            else:
                st.warning(
                    "Thí nghiệm này chưa lưu test_predictions.npz nên không thể dựng ROC/PR. "
                    "Hãy huấn luyện lại mô hình bằng phiên bản pipeline hiện tại."
                )

            st.download_button(
                "Tải bảng đánh giá theo nhãn (CSV)",
                per_path.read_bytes(),
                file_name=f"{selected_exp.name}_per_label_metrics.csv",
                key=f"evaluation_download_{selected_exp.name}",
            )

        st.markdown("### 4. So sánh các thí nghiệm")
        comparison_rows = []
        for folder in experiments:
            file = folder / "metrics.json"
            if not file.exists():
                continue
            try:
                result = json.loads(file.read_text(encoding="utf-8"))
                row = {"Experiment": folder.name}
                for key in ["macro_f1", "micro_f1", "macro_precision", "macro_recall", "hamming_loss"]:
                    row[key] = result.get(key)
                comparison_rows.append(row)
            except Exception:
                continue
        if comparison_rows:
            comparison = pd.DataFrame(comparison_rows)
            st.dataframe(comparison, use_container_width=True)

        st.info(
            "Lưu ý: ROC Curve và Precision–Recall Curve cần lưu y_true và xác suất "
            "dự đoán trên tập đánh giá. Các file metrics hiện có chỉ lưu chỉ số tổng hợp, "
            "nên không thể dựng hai đường cong này một cách chính xác từ F1/AUROC/AUPRC đơn lẻ."
        )


# ============================================================
# 11. ECG PREDICTION
# ============================================================

elif page == "ECG prediction":
    st.subheader("ECG Prediction")
    st.caption(
        "Chọn mô hình đã huấn luyện. Mỗi mô hình sử dụng đúng bộ nhãn "
        "được lưu trong artifact khi huấn luyện."
    )

    input_mode = st.radio(
        "Input",
        ["Choose PTB-XL record", "Upload CSV (12 leads)"],
    )

    signal = None
    sampling_rate = None

    if input_mode == "Choose PTB-XL record":
        db, scp, df, _ = data()

        sampling_rate = st.selectbox("Sampling rate", [100, 500])
        idx = st.number_input(
            "Record row",
            min_value=0,
            max_value=max(0, len(df) - 1),
            value=0,
            step=1,
        )

        if st.button("Load selected record"):
            try:
                signal, sampling_rate = read_ecg(
                    df.iloc[int(idx)], root, sampling_rate
                )
                st.session_state["new_x"] = signal
                st.session_state["new_fs"] = sampling_rate
                st.success("ECG loaded successfully.")
            except Exception as exc:
                st.error(str(exc))

    else:
        uploaded = st.file_uploader(
            "CSV with 12 columns, one time sample per row",
            type=["csv"],
        )
        sampling_rate = st.number_input(
            "CSV sampling rate (Hz)",
            min_value=50,
            max_value=1000,
            value=100,
        )

        if uploaded is not None:
            try:
                signal = pd.read_csv(uploaded, header=None).values.astype("float32")
                if signal.ndim != 2 or signal.shape[1] != 12:
                    raise ValueError("CSV phải có đúng 12 cột tương ứng 12 chuyển đạo.")
                if signal.shape[0] < 10:
                    raise ValueError("CSV có quá ít mẫu tín hiệu.")
                st.session_state["new_x"] = signal
                st.session_state["new_fs"] = int(sampling_rate)
                st.success("CSV loaded successfully.")
            except Exception as exc:
                st.error(str(exc))

    if "new_x" in st.session_state:
        experiments = list_experiments(require_model=True)
        if not experiments:
            st.info("Chưa có model artifact. Hãy huấn luyện mô hình trước.")
        else:
            selected_model = st.selectbox(
                "Trained model",
                experiments,
                format_func=lambda folder: folder.name,
            )
            if st.button("Run prediction"):
                try:
                    result = predict(
                        st.session_state["new_x"],
                        st.session_state["new_fs"],
                        load_model(selected_model),
                    )
                    result_df = pd.DataFrame(result)
                    st.markdown("#### Prediction result")
                    st.dataframe(result_df, use_container_width=True)
                except Exception as exc:
                    st.exception(exc)

    st.warning(
        "Công cụ chỉ phục vụ nghiên cứu và thử nghiệm, "
        "không dùng để chẩn đoán hoặc quyết định điều trị."
    )


# ============================================================
# 12. METHODOLOGY
# ============================================================

elif page == "Methodology":
    st.subheader("Methodology and Reproducibility")

    st.markdown(
        """
        ### Dataset
        - Dataset: PTB-XL.
        - Input: 12-lead ECG.
        - Sampling rate: 100 Hz hoặc 500 Hz.
        - Metadata: `ptbxl_database.csv`.
        - SCP definitions: `scp_statements.csv`.

        ### Classification task
        """
    )

    if task_mode == "diagnostic":
        st.markdown(
            """
            **Diagnostic classification**

            Các mã SCP được chọn khi `diagnostic == 1`, sau đó ánh xạ
            qua `diagnostic_class` thành 5 nhóm:
            - NORM: Normal ECG.
            - MI: Myocardial infarction.
            - STTC: ST/T change.
            - CD: Conduction disturbance.
            - HYP: Hypertrophy.

            Đây là phân loại đa nhãn các nhóm chẩn đoán ECG.
            """
        )
    else:
        st.markdown(
            """
            **Rhythm classification**

            Các mã SCP được chọn khi `rhythm == 1`. Bộ nhãn gồm:
            - SR: Sinus rhythm.
            - AFIB: Atrial fibrillation.
            - STACH: Sinus tachycardia.
            - SARRH: Sinus arrhythmia.
            - SBRAD: Sinus bradycardia.
            - PACE: Pacemaker rhythm.
            - SVARR: Supraventricular arrhythmia.
            - BIGU: Bigeminal pattern.
            - AFLT: Atrial flutter.
            - SVTAC: Supraventricular tachycardia.
            - PSVT: Paroxysmal supraventricular tachycardia.
            - TRIGU: Trigeminal pattern.

            **Giới hạn dữ liệu:** phân bố các nhãn rất mất cân bằng; nhiều nhãn
            hiếm có rất ít mẫu. PTB-XL cũng có tỷ lệ ECG mang đồng thời nhiều
            nhãn rhythm thấp, vì vậy cần thận trọng khi diễn giải đây là bài toán
            multi-label rhythm classification.
            """
        )

    st.markdown(
        """
        ### Data splitting
        - Training: folds 1–8.
        - Validation: fold 9.
        - Testing: fold 10.
        - Patient-level overlap is checked.

        ### Signal processing
        - Butterworth bandpass filtering.
        - Zero-phase forward-backward filtering.
        - Optional power-line notch filtering.
        - Cần đánh giá ảnh hưởng của lọc lên hình thái P-QRS-T.

        ### Model development
        - 1D Convolutional Neural Network.
        - Random Forest using handcrafted ECG features.
        - Multi-label prediction with per-label thresholds.

        ### Evaluation
        - Per-label Precision, Recall, F1-score and Specificity.
        - AUROC and Average Precision.
        - Macro and Micro metrics.
        - Hamming Loss.

        ### Reproducibility and limitations
        - Threshold selection should use validation data only.
        - Test fold 10 should be reserved for final evaluation.
        - Normalization statistics should be estimated from training data only.
        - This prototype is not a medical device.
        - External validation is not implemented.
        """
    )
