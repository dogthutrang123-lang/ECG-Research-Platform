import time,json,pickle
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from .data import split_table,targets,read_ecg
from .features import extract_features
from .metrics import thresholds_from_val,evaluate

ART=Path("artifacts"); ART.mkdir(exist_ok=True)
class Net(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.body=nn.Sequential(
            nn.Conv1d(12,32,7,padding=3),nn.BatchNorm1d(32),nn.ReLU(),nn.MaxPool1d(2),
            nn.Conv1d(32,64,5,padding=2),nn.BatchNorm1d(64),nn.ReLU(),nn.MaxPool1d(2),
            nn.Conv1d(64,128,5,padding=2),nn.BatchNorm1d(128),nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Dropout(.3),nn.Linear(128,n))
    def forward(self,x): return self.body(x)

def stats(frame,root,fs):
    sm=sq=None; n=0
    for _,r in frame.iterrows():
        x,_=read_ecg(r,root,fs); sm=x.sum(0) if sm is None else sm+x.sum(0); sq=(x*x).sum(0) if sq is None else sq+(x*x).sum(0); n+=len(x)
    mean=sm/n; std=np.sqrt(np.maximum(sq/n-mean**2,1e-8))
    return mean.astype("float32"),std.astype("float32")

class DS(Dataset):
    def __init__(self,df,root,labels,fs,st):
        self.df=df.reset_index(drop=True); self.root=root; self.labels=labels; self.fs=fs; self.st=st; self.y=targets(self.df,labels)
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        x,_=read_ecg(self.df.iloc[i],self.root,self.fs); x=(x-self.st[0])/self.st[1]
        return torch.tensor(x.T),torch.tensor(self.y[i])

def predict_net(model,dl,device):
    model.eval(); ps=[]; ys=[]
    with torch.no_grad():
        for x,y in dl: ps.append(torch.sigmoid(model(x.to(device))).cpu().numpy()); ys.append(y.numpy())
    return np.vstack(ys),np.vstack(ps)

def train_cnn(df,root,labels,fs,limit,epochs,batch):
    s=split_table(df); tr=s["train"].head(limit) if limit else s["train"]; va=s["val"]; te=s["test"]
    st=stats(tr,root,fs); dls=[]
    for frame,shuffle in [(tr,True),(va,False),(te,False)]:
        dls.append(DataLoader(DS(frame,root,labels,fs,st),batch_size=batch,shuffle=shuffle,num_workers=0))
    device="cuda" if torch.cuda.is_available() else "cpu"; model=Net(len(labels)).to(device)
    yy=targets(tr,labels); pw=torch.tensor((len(yy)-yy.sum(0))/np.maximum(yy.sum(0),1),device=device)
    lossfn=nn.BCEWithLogitsLoss(pos_weight=pw); opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    best=1e9; best_state=None; wait=0; history=[]
    for ep in range(epochs):
        model.train(); ls=[]
        for x,y in dls[0]:
            x,y=x.to(device),y.to(device); opt.zero_grad(); loss=lossfn(model(x),y); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); ls.append(loss.item())
        model.eval(); vl=[]
        with torch.no_grad():
            for x,y in dls[1]: vl.append(lossfn(model(x.to(device)),y.to(device)).item())
        train_loss=float(np.mean(ls)) if ls else float("nan")
        val_loss=float(np.mean(vl)) if vl else float("nan")
        history.append({"epoch":ep+1,"train_loss":train_loss,"val_loss":val_loss})
        score=val_loss
        if score<best: best=score; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; wait=0
        else:
            wait+=1
            if wait>=5: break
    model.load_state_dict(best_state); yv,pv=predict_net(model,dls[1],device); yt,pt=predict_net(model,dls[2],device)
    from .metrics import thresholds_from_val
    ts=thresholds_from_val(yv,pv); per,summary=evaluate(yt,pt,ts,labels)
    folder=ART/f"cnn1d_{time.strftime('%Y%m%d_%H%M%S')}"; folder.mkdir()
    torch.save(dict(state_dict=model.cpu().state_dict(),labels=labels,fs=fs,mean=st[0],std=st[1],thresholds=ts),folder/"model.pt")
    save_metrics(folder,per,summary,yt,pt)
    (folder/"training_history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
    return folder

def train_rf(df,root,labels,fs,limit):
    s=split_table(df); tr=s["train"].head(limit) if limit else s["train"]; va=s["val"]; te=s["test"]
    def xx(frame): return np.vstack([extract_features(read_ecg(r,root,fs)[0],fs) for _,r in frame.iterrows()])
    xtr,xv,xt=xx(tr),xx(va),xx(te); ytr,yv,yt=[targets(f,labels) for f in (tr,va,te)]
    models=[]
    for j in range(len(labels)):
        m=make_pipeline(SimpleImputer(),RandomForestClassifier(n_estimators=200,class_weight="balanced",n_jobs=-1,random_state=42,min_samples_leaf=2))
        m.fit(xtr,ytr[:,j]); models.append(m)
    def probs(x):
        cols=[]
        for m in models:
            cl=m[-1].classes_; pr=m.predict_proba(x)
            cols.append(pr[:,list(cl).index(1)] if 1 in cl else np.zeros(len(x)))
        return np.column_stack(cols)
    pv=probs(xv); pt=probs(xt)
    from .metrics import thresholds_from_val
    ts=thresholds_from_val(yv,pv); per,summary=evaluate(yt,pt,ts,labels)
    folder=ART/f"random_forest_{time.strftime('%Y%m%d_%H%M%S')}"; folder.mkdir()
    with open(folder/"model.pkl","wb") as f: pickle.dump(dict(models=models,labels=labels,fs=fs,thresholds=ts),f)
    save_metrics(folder,per,summary,yt,pt)
    # Feature names follow the exact order produced by extract_features: 12 leads x 12 features.
    lead_names=["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]
    per_lead=["mean","std","min","max","rms","iqr","power_0.5_5Hz","power_5_15Hz","power_15_40Hz","peak_count","rr_mean_s","rr_std_s"]
    names=[f"{lead}_{feat}" for lead in lead_names for feat in per_lead]
    importances=np.mean([m[-1].feature_importances_ for m in models],axis=0)
    pd.DataFrame({"feature":names,"importance":importances}).sort_values("importance",ascending=False).to_csv(folder/"feature_importance.csv",index=False)
    return folder

def save_metrics(folder,per,summary,y,p):
    (folder/"metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    per.to_csv(folder/"per_label_metrics.csv",index=False); np.savez_compressed(folder/"test_predictions.npz",y_true=y,probabilities=p)
