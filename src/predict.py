import pickle
import numpy as np, torch
from .models import Net
from .features import extract_features

def load_model(folder):
    folder=str(folder)
    import os
    if os.path.exists(os.path.join(folder,"model.pt")):
        a=torch.load(os.path.join(folder,"model.pt"),map_location="cpu",weights_only=False)
        m=Net(len(a["labels"])); m.load_state_dict(a["state_dict"]); m.eval()
        a["model"]=m; a["kind"]="cnn"; return a
    with open(os.path.join(folder,"model.pkl"),"rb") as f: a=pickle.load(f)
    a["kind"]="rf"; return a

def predict(x,fs,a):
    if int(fs)!=int(a["fs"]): raise ValueError(f"Mô hình yêu cầu {a['fs']} Hz.")
    if a["kind"]=="cnn":
        z=((x-a["mean"])/a["std"]).T[None,:,:]
        with torch.no_grad(): p=torch.sigmoid(a["model"](torch.tensor(z))).numpy()[0]
    else:
        z=extract_features(x,fs)[None,:]; vals=[]
        for m in a["models"]:
            c=m[-1].classes_; q=m.predict_proba(z)
            vals.append(q[:,list(c).index(1)][0] if 1 in c else 0.)
        p=np.asarray(vals)
    return [{"Label":l,"Probability":float(v),"Threshold":float(t),"Predicted":bool(v>=t)} for l,v,t in zip(a["labels"],p,a["thresholds"])]
