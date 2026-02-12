#import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# -----------------------------
# Utilities
# -----------------------------
def bpsk_bits(N, seed=0):
    rng = np.random.default_rng(seed)
    return rng.choice([-1.0, +1.0], size=N)

def upsample_zero_interleave(symbols, J):
    """Zero-interleave by factor J: put symbols at multiples of J."""
    u = np.zeros(len(symbols) * J, dtype=float)
    u[::J] = symbols
    return u

def raised_cosine_impulse(beta, J, L, T=1.0):
    """
    g(t) = sinc(pi t/T) * cos(pi beta t/T) / (1 - (2 beta t/T)^2)
    with sinc(pi t/T) implemented via np.sinc(t/T) (since np.sinc(x)=sin(pi x)/(pi x)).
    Sample at Ts = T/J, truncate to [-LT, +LT].
    Returns: g (numpy array), n (sample indices), t (time).
    """
    Ts = T / J
    n = np.arange(-L * J, L * J + 1)  # integer samples
    t = n * Ts

    if beta == 0.0:
        g = np.sinc(t / T)
        return g, n, t

    # compute safely (avoid division by zero near t = ±T/(2β))
    x = t / T
    denom = 1.0 - (2.0 * beta * x) ** 2

    # base formula
    g = np.sinc(x) * np.cos(np.pi * beta * x) / denom

    # Fix rare points extremely close to denom=0 by local limiting (numerical)
    # (This avoids inf/NaN in plots.)
    close = np.isclose(denom, 0.0, atol=1e-12)
    if np.any(close):
        eps = 1e-6 * Ts
        tp = t[close] + eps
        tm = t[close] - eps
        xp = tp / T
        xm = tm / T
        gp = np.sinc(xp) * np.cos(np.pi * beta * xp) / (1.0 - (2.0 * beta * xp) ** 2)
        gm = np.sinc(xm) * np.cos(np.pi * beta * xm) / (1.0 - (2.0 * beta * xm) ** 2)
        g[close] = 0.5 * (gp + gm)

    return g, n, t

def rectangular_impulse(J, T=1.0):
    """
    g(t) = 1/sqrt(T) for 0 < t <= T else 0.
    Discrete-time equivalent at Ts=T/J:
    Use J samples of amplitude 1/sqrt(T). (Time support ~ one symbol.)
    """
    amp = 1.0 / np.sqrt(T)
    return np.ones(J, dtype=float) * amp

def pulse_shape(symbols, g, J):
    """
    Zero-interleave then filter with g. Output length = len(upsampled).
    Using lfilter ensures output length exactly N*J as in your prompt.
    """
    u = upsample_zero_interleave(symbols, J)
    x = signal.lfilter(g, [1.0], u)  # zero initial conditions => zeros outside pattern
    return x

# -----------------------------
# Plot helpers
# -----------------------------
def stem_and_line(ax, n, x, label, stem_every=1, alpha_stem=0.9):
    # line plot
    ax.plot(n, x, linewidth=1.2, label=label)
    # symbol plot (stem) - optionally decimate stems for readability
    idx = np.arange(0, len(n), stem_every)
    markerline, stemlines, baseline = ax.stem(
        n[idx], x[idx], linefmt='-', markerfmt='o', basefmt=' '
    )
    plt.setp(stemlines, linewidth=0.8, alpha=alpha_stem)
    plt.setp(markerline, markersize=3.5, alpha=alpha_stem)

def save_fig(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight")

# -----------------------------
# Main tasks: Fig 2.1, 2.2, 2.3
# -----------------------------
def main():
    #os.makedirs("figures", exist_ok=True)

    T = 1.0

    # -----------------------------
    # (a)(b) Fig 2.1: J=4, beta=0, L=2 and L=4
    # -----------------------------
    N = 32
    symbols = bpsk_bits(N, seed=2026)

    J = 4
    beta = 0.0

    g_L2, _, _ = raised_cosine_impulse(beta=beta, J=J, L=2, T=T)
    g_L4, _, _ = raised_cosine_impulse(beta=beta, J=J, L=4, T=T)

    x_L2 = pulse_shape(symbols, g_L2, J)
    x_L4 = pulse_shape(symbols, g_L4, J)

    n = np.arange(len(x_L2))  # sample index k (at Ts)
    t = n * (T / J)

    fig1, ax1 = plt.subplots()
    stem_and_line(ax1, t, x_L2, label="J=4, β=0, L=2", stem_every=1)
    stem_and_line(ax1, t, x_L4, label="J=4, β=0, L=4", stem_every=1, alpha_stem=0.6)
    ax1.set_title("Fig 2.1: RC pulse-shaped output x(kTs) (β=0) with L=2 and L=4")
    ax1.set_xlabel("Time (t = kTs, with Ts=T/J)")
    ax1.set_ylabel("x(kTs)")
    ax1.grid(True)
    ax1.legend()
    save_fig(fig1, "figures/Fig2_1_xkTs_J4_beta0_L2_L4.png")

    # -----------------------------
    # (c) Fig 2.2: J=8, L=4, beta=0,0.5,1
    # -----------------------------
    J = 8
    L = 4
    betas = [0.0, 0.5, 1.0]

    fig2, ax2 = plt.subplots()
    for b in betas:
        g, _, _ = raised_cosine_impulse(beta=b, J=J, L=L, T=T)
        x = pulse_shape(symbols, g, J)
        n2 = np.arange(len(x))
        t2 = n2 * (T / J)
        # stems can get dense for J=8; show stems every 2 samples
        stem_and_line(ax2, t2, x, label=f"J=8, L=4, β={b}", stem_every=2, alpha_stem=0.7)

    ax2.set_title("Fig 2.2: x(kTs) for different roll-off β (J=8, L=4)")
    ax2.set_xlabel("Time (t = kTs, with Ts=T/J)")
    ax2.set_ylabel("x(kTs)")
    ax2.grid(True)
    ax2.legend()
    save_fig(fig2, "figures/Fig2_2_xkTs_J8_L4_beta_0_05_1.png")

    # -----------------------------
    # (d) Fig 2.3: PSD via averaged periodogram
    # RC: beta=0.5, J=8, L=4, R=100 runs, N=1024
    # Also rectangular shaping
    # -----------------------------
    R = 100
    Npsd = 1024
    J = 8
    L = 4
    beta = 0.5
    Nfft = Npsd * J  # 8192

    Ts = T / J
    Fs = 1.0 / Ts

    g_rc, _, _ = raised_cosine_impulse(beta=beta, J=J, L=L, T=T)
    g_rect = rectangular_impulse(J=J, T=T)

    psd_rc_acc = np.zeros(Nfft, dtype=float)
    psd_rect_acc = np.zeros(Nfft, dtype=float)

    rng = np.random.default_rng(7)

    for r in range(R):
        syms = rng.choice([-1.0, +1.0], size=Npsd)

        x_rc = pulse_shape(syms, g_rc, J)         # length Npsd*J
        x_rect = pulse_shape(syms, g_rect, J)     # length Npsd*J

        Xrc = np.fft.fft(x_rc, n=Nfft)
        Xre = np.fft.fft(x_rect, n=Nfft)

        # periodogram (basic scaling; shape comparison is the main goal)
        psd_rc_acc += (np.abs(Xrc) ** 2) / Nfft
        psd_rect_acc += (np.abs(Xre) ** 2) / Nfft

    psd_rc = psd_rc_acc / R
    psd_rect = psd_rect_acc / R

    # frequency axis (shifted)
    f = np.fft.fftfreq(Nfft, d=Ts)  # Hz if T in seconds; here T=1 => normalized time
    fshift = np.fft.fftshift(f)
    psd_rc_s = np.fft.fftshift(psd_rc)
    psd_rect_s = np.fft.fftshift(psd_rect)

    fig3, ax3 = plt.subplots()
    ax3.plot(fshift / Fs, 10 * np.log10(psd_rc_s + 1e-15), label="RC (β=0.5, J=8, L=4)")
    ax3.plot(fshift / Fs, 10 * np.log10(psd_rect_s + 1e-15), label="Rectangular pulse (1 symbol)")

    ax3.set_title("Fig 2.3: PSD estimate Sx(f) via averaged periodogram (R=100, N=1024)")
    ax3.set_xlabel("Normalized frequency (f/Fs)")
    ax3.set_ylabel("PSD (dB, arbitrary reference)")
    ax3.grid(True)
    ax3.legend()
    save_fig(fig3, "figures/Fig2_3_PSD_RC_vs_Rectangular.png")

    plt.show()

if __name__ == "__main__":
    main()
