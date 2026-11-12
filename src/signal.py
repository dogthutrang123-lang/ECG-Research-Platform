import numpy as np
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt

def filter_ecg(x, fs, low=0.5, high=40.0, notch=None, order=4):
    x=np.asarray(x,dtype=np.float32)
    nyq=fs/2
    if not (0 < low < high < nyq):
        raise ValueError(f"Bandpass phải thỏa 0 < low < high < Nyquist ({nyq:g} Hz).")
    sos=butter(order,[low,high],btype="bandpass",fs=fs,output="sos")
    y=sosfiltfilt(sos,x,axis=0)
    if notch is not None:
        if not (0 < notch < nyq):
            raise ValueError("Notch frequency phải nhỏ hơn Nyquist.")
        b,a=iirnotch(notch,Q=30,fs=fs)
        y=filtfilt(b,a,y,axis=0)
    return y.astype(np.float32)
