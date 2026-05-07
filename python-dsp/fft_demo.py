"""
Fast Fourier Transform (FFT) Demo
IEEE Signal Processing Society — Kalasalingam University
Author: Shanmukha Srihari

Demonstrates FFT of a composite sinusoidal signal and
identifies frequency components from the spectrum.
"""

import numpy as np
import matplotlib.pyplot as plt

# ---- Signal Parameters ----
Fs = 1000           # Sampling frequency (Hz)
T = 1 / Fs          # Sampling period
N = 1000            # Number of samples
t = np.arange(N) * T  # Time vector

# ---- Composite Signal: 50 Hz + 120 Hz ----
f1, f2 = 50, 120
x = 0.7 * np.sin(2 * np.pi * f1 * t) + np.sin(2 * np.pi * f2 * t)
x_noisy = x + 0.5 * np.random.randn(N)  # Add noise

# ---- Compute FFT ----
X = np.fft.fft(x_noisy)
freqs = np.fft.fftfreq(N, T)

# Single-sided spectrum
half_N = N // 2
magnitude = (2 / N) * np.abs(X[:half_N])
freqs_pos = freqs[:half_N]

# ---- Plot ----
fig, axes = plt.subplots(2, 1, figsize=(10, 7))

axes[0].plot(t[:200], x_noisy[:200], 'b', linewidth=0.8)
axes[0].set_title('Time Domain Signal (First 200 samples)')
axes[0].set_xlabel('Time (s)')
axes[0].set_ylabel('Amplitude')
axes[0].grid(True, alpha=0.3)

axes[1].plot(freqs_pos, magnitude, 'r', linewidth=1)
axes[1].set_title('Frequency Spectrum (FFT)')
axes[1].set_xlabel('Frequency (Hz)')
axes[1].set_ylabel('|X(f)|')
axes[1].set_xlim(0, 200)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fft_output.png', dpi=150)
plt.show()

print(f"Dominant frequencies detected: {f1} Hz and {f2} Hz")
print(f"Total samples: {N}, Sampling rate: {Fs} Hz")
