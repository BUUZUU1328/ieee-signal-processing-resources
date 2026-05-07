"""
FIR & IIR Digital Filter Design
IEEE Signal Processing Society — Kalasalingam University
Author: Shanmukha Srihari

Designs lowpass FIR and Butterworth IIR filters,
applies them to a noisy signal, and compares results.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# ---- Parameters ----
Fs = 1000           # Sampling frequency (Hz)
fc = 100            # Cutoff frequency (Hz)
N_signal = 1000     # Signal length
t = np.linspace(0, 1, N_signal)

# ---- Test Signal ----
# 50 Hz (keep) + 300 Hz (remove as noise)
x = np.sin(2 * np.pi * 50 * t) + 0.5 * np.sin(2 * np.pi * 300 * t)
x_noisy = x + 0.3 * np.random.randn(N_signal)

# ---- FIR Lowpass Filter (windowed sinc) ----
fir_order = 101
fir_coeffs = signal.firwin(fir_order, fc / (Fs / 2))  # Normalized cutoff
y_fir = signal.lfilter(fir_coeffs, 1.0, x_noisy)

# ---- IIR Butterworth Lowpass Filter ----
iir_order = 5
b, a = signal.butter(iir_order, fc / (Fs / 2), btype='low')
y_iir = signal.filtfilt(b, a, x_noisy)  # Zero-phase filtering

# ---- Plot Results ----
fig, axes = plt.subplots(3, 1, figsize=(10, 9))

axes[0].plot(t, x_noisy, 'gray', linewidth=0.7, alpha=0.8)
axes[0].set_title('Noisy Input Signal')
axes[0].set_ylabel('Amplitude')
axes[0].grid(True, alpha=0.3)

axes[1].plot(t, y_fir, 'b', linewidth=1)
axes[1].set_title(f'FIR Lowpass Filter Output (Order {fir_order})')
axes[1].set_ylabel('Amplitude')
axes[1].grid(True, alpha=0.3)

axes[2].plot(t, y_iir, 'r', linewidth=1)
axes[2].set_title(f'IIR Butterworth Filter Output (Order {iir_order})')
axes[2].set_xlabel('Time (s)')
axes[2].set_ylabel('Amplitude')
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('filter_output.png', dpi=150)
plt.show()

print("FIR Filter Coefficients Shape:", fir_coeffs.shape)
print("IIR Filter (b, a) coefficients computed.")
print("Filters applied successfully!")
