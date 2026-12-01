import numpy as np
import matplotlib.pyplot as plt

from stft import sqrt_hann, stft

# plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
#                      "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 1.4})
# BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"

rng = np.random.default_rng(0)
fs = 44100
T = 4.0 # seconds of signal
n = int(fs * T)
c = 343.0

x = rng.standard_normal(20000)
Nw = 1024
hop = 256
Xt = stft(x, sqrt_hann(Nw), hop)
m = 10

