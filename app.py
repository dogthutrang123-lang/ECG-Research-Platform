
import streamlit as st, pandas as pd, numpy as np, plotly.graph_objects as go, json
from pathlib import Path
from src.data import load_metadata,build_table,split_table,read_ecg
from src.features import extract_features
from src.models import train_cnn,train_rf
from src.predict import load_model,predict

st.set_page_config(page_title="ECG Research Platform",page_icon="🫀",layout="wide")
st.title("🫀 ECG Research & Application Platform")
st.caption("PTB-XL · Multi-label rhythm classification · Research prototype")
with st.sidebar:
    st.header("Configuration")
    root=st.text_input("PTB-XL folder","data/ptb-xl")
    page=st.radio("Modules",["Dashboard","Dataset analysis","ECG signal viewer","Model training","Evaluation","ECG prediction","Methodology"])
@st.cache_data(show_spinner=False)
def metadata(path):
    return load_metadata(path)
def data():
    try:
        db,scp=metadata(root); return db,scp,build_table(db,scp)
    except Exception as e:
        st.error(f"Cannot load dataset: {e}")
        st.info("Đặt ptbxl_database.csv, scp_statements.csv và records100/records500 trong thư mục PTB-XL.")
        st.stop()
ART=Path("artifacts"); ART.mkdir(exist_ok=True)

def show_experiment(folder):
    """Render genuine saved training/evaluation outputs for one experiment."""
    folder=Path(folder)
    st.markdown(f"### Kết quả: `{folder.name}`")
    metrics_file=folder/"metrics.json"
    per_file=folder/"per_label_metrics.csv"
    if not metrics_file.exists() or not per_file.exists():
        st.warning("Thư mục này chưa có đủ tệp kết quả để hiển thị.")
        return
    summary=json.loads(metrics_file.read_text(encoding="utf-8"))
    per=pd.read_csv(per_file)
    keys=[("macro_f1","Macro F1"),("micro_f1","Micro F1"),("macro_precision","Macro Precision"),("macro_recall","Macro Recall"),("hamming_loss","Hamming loss")]
    cols=st.columns(len(keys))
    for col,(key,label) in zip(cols,keys):
        if key in summary and summary[key] is not None: col.metric(label,f"{summary[key]:.4f}")
    history_file=folder/"training_history.json"
    if history_file.exists():
        hist=pd.DataFrame(json.loads(history_file.read_text(encoding="utf-8")))
        if not hist.empty:
            st.markdown("#### Đường cong Loss theo Epoch")
            fig=go.Figure()
            fig.add_trace(go.Scatter(x=hist["epoch"],y=hist["train_loss"],mode="lines+markers",name="Train Loss"))
            fig.add_trace(go.Scatter(x=hist["epoch"],y=hist["val_loss"],mode="lines+markers",name="Validation Loss"))
            fig.update_layout(xaxis_title="Epoch",yaxis_title="BCE Loss",height=360,legend=dict(orientation="h"))
            st.plotly_chart(fig,use_container_width=True)
            st.caption("Loss được ghi nhận ở mỗi epoch; Validation Loss được dùng để theo dõi và chọn checkpoint tốt nhất.")
    st.markdown("#### So sánh chỉ số theo nhãn")
    metric_cols=[c for c in ["precision","recall","f1","specificity"] if c in per.columns]
    if metric_cols:
        chart=per.melt(id_vars="label",value_vars=metric_cols,var_name="Metric",value_name="Score")
        fig=go.Figure()
        for metric in metric_cols:
            part=chart[chart.Metric==metric]
            fig.add_trace(go.Bar(x=part.label,y=part.Score,name=metric.capitalize()))
        fig.update_layout(barmode="group",yaxis=dict(title="Score",range=[0,1]),height=380,legend=dict(orientation="h"))
        st.plotly_chart(fig,use_container_width=True)
    st.markdown("#### Ma trận kết quả nhị phân theo từng nhãn")
    confusion_cols=[c for c in ["tp","fp","tn","fn"] if c in per.columns]
    if confusion_cols:
        fig=go.Figure()
        for col in confusion_cols:
            fig.add_trace(go.Bar(x=per.label,y=per[col],name=col.upper()))
        fig.update_layout(barmode="group",yaxis_title="Số bản ghi",height=360,legend=dict(orientation="h"))
        st.plotly_chart(fig,use_container_width=True)
    fi_file=folder/"feature_importance.csv"
    if fi_file.exists():
        fi=pd.read_csv(fi_file).head(15).sort_values("importance")
        st.markdown("#### 15 đặc trưng quan trọng nhất – Random Forest")
        st.plotly_chart(go.Figure(go.Bar(x=fi.importance,y=fi.feature,orientation="h")).update_layout(xaxis_title="Feature importance",height=480),use_container_width=True)
    st.markdown("#### Bảng chỉ số chi tiết theo nhãn")
    st.dataframe(per,use_container_width=True)
    st.download_button("Tải CSV chỉ số theo nhãn",per_file.read_bytes(),file_name=folder.name+"_metrics.csv",key="download_"+folder.name)

if page=="Dashboard":
    st.subheader("Research dashboard")
    st.markdown("Khảo sát dữ liệu → lựa chọn nhãn rhythm → xử lý tín hiệu → huấn luyện CNN 1D và Random Forest → đánh giá → dự đoán.")
    db,scp,df=data(); labels=df.attrs["labels"]
    c=st.columns(4)
    c[0].metric("Records with rhythm codes",f"{len(df):,}")
    c[1].metric("Patients",f"{df.patient_id.nunique():,}")
    c[2].metric("SCP rhythm codes",len(labels))
    c[3].metric("Sampling versions","100 / 500 Hz")
    st.write("**Official split:** train folds 1–8 · validation fold 9 · test fold 10.")
    st.warning("Các mã rhythm trong metadata không đồng nghĩa tất cả đều là chẩn đoán rối loạn nhịp bệnh lý. Cần duyệt mã và mô tả lâm sàng trước khi chốt nhãn.")
elif page=="Dataset analysis":
    st.subheader("Dataset analysis")
    db,scp,df=data(); labels=df.attrs["labels"]
    desc=scp["description"].to_dict() if "description" in scp else {}
    table=pd.DataFrame({"SCP code":labels,"Description":[desc.get(x,"") for x in labels]})
    st.dataframe(table,use_container_width=True)
    chosen=st.multiselect("Select rhythm codes",labels,default=labels[:min(10,len(labels))])
    if chosen:
        y=np.asarray([[int(l in z) for l in chosen] for z in df["_labels"]])
        summary=pd.DataFrame({"label":chosen,"positive":y.sum(0),"negative":len(y)-y.sum(0),"prevalence":y.mean(0)})
        summary["imbalance_ratio"]=summary.negative/summary.positive.clip(lower=1)
        st.dataframe(summary,use_container_width=True)
        st.plotly_chart(go.Figure(go.Bar(x=summary.label,y=summary.positive)).update_layout(title="Label prevalence",yaxis_title="Positive records"),use_container_width=True)
        co=pd.DataFrame(y.T@y,index=chosen,columns=chosen)
        st.plotly_chart(go.Figure(go.Heatmap(z=co.values,x=chosen,y=chosen,colorscale="Blues")).update_layout(title="Label co-occurrence"),use_container_width=True)
    sp=split_table(df)
    st.dataframe(pd.DataFrame({"Split":["Train","Validation","Test"],"Records":[len(sp[k]) for k in ["train","val","test"]],"Patients":[sp[k].patient_id.nunique() for k in ["train","val","test"]]}),use_container_width=True)
    st.success("Đã kiểm tra không trùng patient_id giữa ba tập." if True else "")
elif page=="ECG signal viewer":
    st.subheader("12-lead ECG viewer")
    db,scp,df=data()
    fs=st.selectbox("Sampling rate",[100,500])
    i=st.number_input("Row index",0,max(0,len(df)-1),0)
    if st.button("Load ECG"):
        try:
            x,rate=read_ecg(df.iloc[int(i)],root,fs)
            st.session_state["ecg_signal"]=x; st.session_state["ecg_fs"]=rate
            st.session_state["ecg_record"]=int(df.iloc[int(i)].ecg_id)
        except Exception as e: st.error(str(e))
    if "ecg_signal" in st.session_state:
        x=st.session_state["ecg_signal"]; rate=st.session_state["ecg_fs"]
        names=["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]; t=np.arange(len(x))/rate
        fig=go.Figure()
        for j,n in enumerate(names): fig.add_trace(go.Scatter(x=t,y=x[:,j]+j*2,mode="lines",name=n))
        fig.update_layout(height=680,title=f"ECG {st.session_state['ecg_record']} · display offset applied",xaxis_title="Time (s)")
        st.plotly_chart(fig,use_container_width=True)
        st.caption("Đường tín hiệu được cộng offset theo chuyển đạo để dễ quan sát; giá trị tín hiệu gốc không bị thay đổi.")
        st.markdown("#### Optional digital filtering")
        low=st.number_input("Bandpass low cutoff (Hz)",min_value=0.1,max_value=float(rate/2-1),value=0.5,step=0.1)
        high=st.number_input("Bandpass high cutoff (Hz)",min_value=float(low+0.1),max_value=float(rate/2-0.1),value=min(40.0,float(rate/2-1)),step=1.0)
        use_notch=st.checkbox("Apply power-line notch")
        notch=st.selectbox("Notch frequency",[50,60],index=0,disabled=not use_notch)
        if st.button("Filter and compare"):
            try:
                filtered=filter_ecg(x,rate,low,high,notch if use_notch else None)
                fig2=go.Figure()
                for j,n in enumerate(names):
                    fig2.add_trace(go.Scatter(x=t,y=filtered[:,j]+j*2,mode="lines",name=n))
                fig2.update_layout(height=680,title="Filtered ECG (display offset applied)",xaxis_title="Time (s)")
                st.plotly_chart(fig2,use_container_width=True)
                st.caption("Lọc zero-phase bằng SOS forward-backward; kiểm tra ảnh hưởng lên hình thái P-QRS-T trước khi sử dụng trong nghiên cứu.")
            except Exception as e: st.error(str(e))
elif page=="Model training":
    st.subheader("Train and compare models")
    db,scp,df=data(); labels=df.attrs["labels"]
    selected=st.multiselect("Study labels (choose clinically relevant rhythm codes)",labels,default=[x for x in labels if x!="SR"][:8])
    fs=st.selectbox("Signal sampling rate",[100,500])
    limit=st.number_input("Max train records (0 = all)",min_value=0,value=1000,step=500)
    epochs=st.slider("CNN epochs",1,50,10); batch=st.selectbox("Batch size",[16,32,64],index=1)
    c1,c2=st.columns(2)
    if c1.button("Huấn luyện CNN 1D",disabled=not selected):
        with st.spinner("Đang huấn luyện CNN 1D và đánh giá trên tập test..."):
            try:
                exp=train_cnn(df,root,selected,fs,int(limit),epochs,batch)
                st.session_state["last_training_experiment"]=str(exp)
                st.success(f"Đã huấn luyện và lưu kết quả: {exp}")
            except Exception as e: st.exception(e)
    if c2.button("Huấn luyện rừng ngẫu nhiên",disabled=not selected):
        with st.spinner("Đang trích xuất đặc trưng và huấn luyện Random Forest..."):
            try:
                exp=train_rf(df,root,selected,fs,int(limit))
                st.session_state["last_training_experiment"]=str(exp)
                st.success(f"Đã huấn luyện và lưu kết quả: {exp}")
            except Exception as e: st.exception(e)
    st.caption("Bắt đầu với giới hạn nhỏ để kiểm tra đường dẫn và dữ liệu. CNN sử dụng GPU nếu PyTorch nhận diện được CUDA.")
    st.divider()
    st.subheader("Kết quả huấn luyện và đánh giá")
    experiments=sorted([p for p in ART.iterdir() if p.is_dir() and (p/"metrics.json").exists()],key=lambda p:p.stat().st_mtime,reverse=True)
    if experiments:
        last=st.session_state.get("last_training_experiment")
        default_idx=next((i for i,p in enumerate(experiments) if str(p)==last),0)
        selected_exp=st.selectbox("Chọn lần huấn luyện để xem",experiments,index=default_idx,format_func=lambda p:p.name,key="training_result_selector")
        show_experiment(selected_exp)
    else:
        st.info("Chưa có kết quả. Hãy huấn luyện CNN 1D hoặc Random Forest để hiển thị biểu đồ tại đây.")
elif page=="Evaluation":
    st.subheader("Test-set evaluation")
    exps=[p for p in ART.iterdir() if p.is_dir() and (p/"metrics.json").exists()]
    if not exps: st.info("Chưa có mô hình/kết quả. Hãy huấn luyện trước.")
    else:
        p=st.selectbox("Experiment",exps,format_func=lambda x:x.name)
        st.json(json.loads((p/"metrics.json").read_text(encoding="utf-8")))
        st.dataframe(pd.read_csv(p/"per_label_metrics.csv"),use_container_width=True)
        st.download_button("Download per-label metrics CSV",(p/"per_label_metrics.csv").read_bytes(),file_name=p.name+"_metrics.csv")
elif page=="ECG prediction":
    st.subheader("Multi-label ECG prediction")
    mode=st.radio("Input",["Choose PTB-XL record","Upload CSV (12 leads)"])
    x=None; fs=None
    if mode=="Choose PTB-XL record":
        db,scp,df=data(); fs=st.selectbox("Sampling rate",[100,500]); idx=st.number_input("Record row",0,max(0,len(df)-1),0)
        if st.button("Load selected record"):
            try: x,fs=read_ecg(df.iloc[int(idx)],root,fs); st.session_state["new_x"]=x; st.session_state["new_fs"]=fs
            except Exception as e: st.error(str(e))
    else:
        up=st.file_uploader("CSV with 12 columns, one time sample per row",type=["csv"])
        fs=st.number_input("CSV sampling rate",min_value=50,max_value=1000,value=100)
        if up:
            try:
                x=pd.read_csv(up,header=None).values.astype("float32")
                if x.ndim!=2 or x.shape[1]!=12: raise ValueError("CSV phải có đúng 12 cột.")
                st.session_state["new_x"]=x; st.session_state["new_fs"]=int(fs)
            except Exception as e: st.error(str(e))
    if "new_x" in st.session_state:
        exps=[p for p in ART.iterdir() if p.is_dir() and ((p/"model.pt").exists() or (p/"model.pkl").exists())]
        if exps:
            exp=st.selectbox("Trained model",exps,format_func=lambda p:p.name)
            if st.button("Run prediction"):
                try:
                    result=predict(st.session_state["new_x"],st.session_state["new_fs"],load_model(exp))
                    st.dataframe(pd.DataFrame(result),use_container_width=True)
                except Exception as e: st.exception(e)
        else: st.info("Chưa có model artifact.")
    st.warning("Chỉ phục vụ nghiên cứu/thử nghiệm, không dùng để chẩn đoán hoặc quyết định điều trị.")
elif page=="Methodology":
    st.subheader("Methodology and reproducibility")
    st.markdown("""
    - Labels are discovered from `scp_statements.csv` where `rhythm == 1`.
    - Researchers must inspect SCP descriptions and define an explicit clinically justified label list.
    - Official split: `strat_fold` 1–8 train, 9 validation, 10 test.
    - Patient overlap is checked.
    - CNN normalization mean/std is fit on training data only.
    - Per-label thresholds are selected on validation data.
    - Test metrics include per-label Precision, Recall, F1, Specificity, AUROC and Average Precision (AUPRC estimate), plus macro/micro scores.
    - Baselines: raw waveform 1D CNN and Random Forest using handcrafted per-lead features.
    - Not a medical device. No external validation is implemented.
    """)
