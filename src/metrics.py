import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support,roc_auc_score,average_precision_score,hamming_loss,confusion_matrix

def thresholds_from_val(y,p):
    ts=[]
    for i in range(y.shape[1]):
        best=(0.5,-1)
        for t in np.arange(.1,.91,.05):
            z=p[:,i]>=t
            tp=((z==1)&(y[:,i]==1)).sum(); fp=((z==1)&(y[:,i]==0)).sum(); fn=((z==0)&(y[:,i]==1)).sum()
            f=2*tp/max(1,2*tp+fp+fn)
            if f>best[1]: best=(float(t),f)
        ts.append(best[0])
    return ts

def evaluate(y,p,ts,labels):
    pred=(p>=np.asarray(ts)[None,:]).astype(int)
    pr,re,f1,_=precision_recall_fscore_support(y,pred,average=None,zero_division=0)
    rows=[]
    for i,l in enumerate(labels):
        tn,fp,fn,tp=confusion_matrix(y[:,i],pred[:,i],labels=[0,1]).ravel()
        auc=roc_auc_score(y[:,i],p[:,i]) if len(np.unique(y[:,i]))==2 else None
        ap=average_precision_score(y[:,i],p[:,i]) if y[:,i].sum()>0 else None
        rows.append(dict(label=l,support=int(y[:,i].sum()),negative_support=int((1-y[:,i]).sum()),prevalence=float(y[:,i].mean()),precision=pr[i],recall=re[i],f1=f1[i],specificity=tn/max(1,tn+fp),auroc=auc,auprc=ap,tp=int(tp),fp=int(fp),tn=int(tn),fn=int(fn),threshold=float(ts[i])))
    ma=precision_recall_fscore_support(y,pred,average="macro",zero_division=0)
    mi=precision_recall_fscore_support(y,pred,average="micro",zero_division=0)
    return pd.DataFrame(rows),dict(macro_precision=float(ma[0]),macro_recall=float(ma[1]),macro_f1=float(ma[2]),micro_precision=float(mi[0]),micro_recall=float(mi[1]),micro_f1=float(mi[2]),hamming_loss=float(hamming_loss(y,pred)))
