# 📡 Raised Cosine Pulse Shaping & Spectral Analysis

A simulation-based study of **Raised Cosine (RC) pulse shaping** for BPSK transmission, including time-domain waveform analysis and Power Spectral Density (PSD) estimation using Monte Carlo simulations.

---

## 📌 Project Objective

This project explores:

- Discrete-time implementation of a continuous-time Raised Cosine pulse
- Effect of truncation length \(L\)
- Effect of roll-off factor \( \beta \)
- Spectral analysis via averaged periodogram
- Comparison with rectangular pulse shaping

The system models a BPSK transmitter with zero-interleaving and pulse shaping.

---

## 📐 Mathematical Model

The continuous-time Raised Cosine pulse:

\[
g(t) = \text{Sinc}\left(\frac{\pi t}{T}\right)
\cdot
\frac{\cos\left(\frac{\pi \beta t}{T}\right)}
{1 - \frac{4\beta^2 t^2}{T^2}}
\]

Where:

- \(T\) = symbol duration  
- \(0 \le \beta \le 1\) = roll-off (excess bandwidth) factor  
- \( \text{Sinc}(x) = \frac{\sin(x)}{x} \)

### Discrete-Time Implementation

- Sampling period:  
  \[
  T_s = \frac{T}{J}
  \]
- Oversampling factor: \(J\)
- Truncation: \(2LT\) total duration
- Input symbols: \(I(k) \in \{+1,-1\}\)

---

## ⚙️ System Architecture

