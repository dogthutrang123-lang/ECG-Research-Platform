import numpy as np
from scipy.signal import welch, find_peaks

def extract_features(x,fs):
    out=[]
    for sig in np.asarray(x).T:
        sig=np.nan_to_num(sig)
        out += [np.mean(sig),np.std(sig),np.min(sig),np.max(sig),
                np.sqrt(np.mean(sig**2)),np.percentile(sig,75)-np.percentile(sig,25)]
        f,p=welch(sig,fs=fs,nperseg=min(256,len(sig)))
        out += [np.sum(p[(f>=a)&(f<b)]) for a,b in [(0.5,5),(5,15),(15,40)]]
        peaks,_=find_peaks(sig,distance=max(1,int(.25*fs)),prominence=max(1e-8,.5*np.std(sig)))
        rr=np.diff(peaks)/fs
        out += [len(peaks),np.mean(rr) if len(rr) else 0,np.std(rr) if len(rr) else 0]
    return np.nan_to_num(np.asarray(out,dtype=np.float32))
