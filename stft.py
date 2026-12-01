import numpy as np
import scipy.fft as fft
def sqrt_hann(N):
    return np.sqrt(0.5-0.5*np.cos(2*np.pi *np.arange(N)/N))


def stft(sig, win, hop):
    sig = np.asarray(sig, dtype = float)
    N = len(win)
    pad = N-hop
    tail = pad + (pad+len(sig))%hop
    sigp = np.concatenate([np.zeros(pad), sig, np.zeros(tail)])
    M = 1 + (len(sig)-N)//hop
    idx = hop*np.arange(M)[:, None] + np.arange(N)[None, :]
    frames = sigp[idx] * win 
    return fft.rfft(frames, axis = 1)

def istft(X, win, hop, length, win_s = None):
    N = len(win)
    pad = N-hop
    win_s = win if win_s is None else win_s
    frames = fft.irfft(X, n = N, axis = 1) * win_s
    M = frames.shape[0]
    out_len = N + hop * (M-1)
    y, norm = np.zeros(out_len), np.zeros(out_len)
    for m in range(M):
        sl = slice(m*hop, m*hop + N)
        y[sl] += frames[m]
        norm[sl] += win * win_s
    y /= np.where(norm > 1e-12, norm, 1.0)
    return y[pad: pad + length]

def  