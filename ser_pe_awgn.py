import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erfc

# -----------------------------
# Helpers: Q-function + bounds
# -----------------------------
def Q(x):
    # Q(x) = 0.5 * erfc(x / sqrt(2))
    return 0.5 * erfc(x / np.sqrt(2))

def chernoff_Q(x):
    # Chernoff bound: Q(x) <= 0.5 * exp(-x^2/2)
    return 0.5 * np.exp(-0.5 * x**2)

# -----------------------------
# Theoretical symbol error P_E
# -----------------------------
def pe_bpsk(Eb, sigma2):
    # BPSK symbol error = bit error
    snr_lin = Eb / sigma2
    return Q(np.sqrt(snr_lin))

def pe_qpsk(Eb, sigma2):
    # QPSK = two orthogonal BPSKs
    Pb = Q(np.sqrt(Eb / sigma2))
    return 2 * Pb - Pb**2

def pe_square_mqam(Eb, sigma2, M):
    # Standard closed-form for square M-QAM symbol error in AWGN
    k = int(np.log2(M))
    Es = k * Eb
    N0 = 2 * sigma2
    a = 2 * (1 - 1 / np.sqrt(M))
    arg = np.sqrt((3 * Es) / ((M - 1) * N0))
    return 1 - (1 - a * Q(arg))**2

# -----------------------------------------
# Union bounds for QPSK as asked in part (b)
# -----------------------------------------
def qpsk_union_bound_all_pairs(Eb, sigma2):
    # QPSK points: (+/-d, +/-d), with d = sqrt(Eb) when Eb=1
    # pairwise distances from one symbol:
    # 2 nearest neighbours at distance 2d, and 1 diagonal neighbour at distance 2*sqrt(2)*d
    d = np.sqrt(Eb)
    sigma = np.sqrt(sigma2)
    p_near = Q((2 * d) / (2 * sigma))            # Q(d/sigma)
    p_diag = Q((2 * np.sqrt(2) * d) / (2 * sigma))  # Q(sqrt(2)*d/sigma)
    return 2 * p_near + p_diag

def qpsk_union_bound_nearest(Eb, sigma2):
    d = np.sqrt(Eb)
    sigma = np.sqrt(sigma2)
    p_near = Q((2 * d) / (2 * sigma))  # Q(d/sigma)
    return 2 * p_near

def qpsk_union_bound_nearest_chernoff(Eb, sigma2):
    d = np.sqrt(Eb)
    sigma = np.sqrt(sigma2)
    x = (2 * d) / (2 * sigma)  # d/sigma
    return 2 * chernoff_Q(x)

# -----------------------------
# Simulation: QPSK SER/BER
# -----------------------------
def simulate_qpsk_ser_ber(Eb, sigma2, N=100_000, seed=0):
    rng = np.random.default_rng(seed)
    sigma = np.sqrt(sigma2)

    # Gray mapping for QPSK: bits -> signs
    # bI=0 -> -1, bI=1 -> +1 ; bQ=0 -> -1, bQ=1 -> +1
    bI = (rng.random(N) > 0.5).astype(np.int8)
    bQ = (rng.random(N) > 0.5).astype(np.int8)

    d = np.sqrt(Eb)  # as per prompt, d = sqrt(Eb) = 1 when Eb=1
    sI = (2 * bI - 1) * d
    sQ = (2 * bQ - 1) * d
    s = sI + 1j * sQ

    n = rng.normal(0, sigma, N) + 1j * rng.normal(0, sigma, N)
    r = s + n

    # ML detection = sign slicing
    bhatI = (np.real(r) > 0).astype(np.int8)
    bhatQ = (np.imag(r) > 0).astype(np.int8)

    sym_err = (bhatI != bI) | (bhatQ != bQ)
    ser = np.mean(sym_err)
    ber = (np.mean(bhatI != bI) + np.mean(bhatQ != bQ)) / 2
    return ser, ber

# -----------------------------
# Simulation: 16-QAM SER/BER (Gray)
# -----------------------------
# 4-PAM Gray mapping per dimension (2 bits):
# 00 -> -3d, 01 -> -d, 11 -> +d, 10 -> +3d
pam_gray_levels = np.array([-3, -1, +1, +3], dtype=float)
pam_gray_bits = np.array([[0,0],[0,1],[1,1],[1,0]], dtype=np.int8)

def bits2pam_gray(b1, b0, d):
    # index by Gray code: (b1,b0) in {00,01,11,10}
    # map to indices [0,1,2,3] based on those pairs
    idx = (b1 << 1) | b0
    # idx values: 0(00),1(01),2(10),3(11) not Gray-ordered -> remap:
    # desired order: 00->0, 01->1, 11->2, 10->3
    remap = np.array([0, 1, 3, 2], dtype=np.int8)  # maps binary idx to Gray-order index
    return pam_gray_levels[remap[idx]] * d

def pam_gray_slice(x, d):
    # slice to nearest of [-3d, -d, +d, +3d]
    levels = pam_gray_levels * d
    # vectorized nearest-level decision
    # (x - levels)^2 minimized
    idx = np.argmin((x[:, None] - levels[None, :])**2, axis=1)
    # idx is Gray-order index already in [0,1,2,3]
    # convert back to bits using pam_gray_bits
    b = pam_gray_bits[idx]
    return levels[idx], b[:,0], b[:,1]

def simulate_16qam_ser_ber(Eb, sigma2, N=100_000, seed=0):
    rng = np.random.default_rng(seed)
    sigma = np.sqrt(sigma2)

    # Es = 4Eb for 16-QAM; for square 16-QAM, average Es = 10 d^2
    # => d = sqrt(Es/10) = sqrt(4Eb/10) = sqrt(0.4Eb)
    d = np.sqrt(0.4 * Eb)

    # generate 4 bits per symbol: (I:2 bits, Q:2 bits)
    bI1 = (rng.random(N) > 0.5).astype(np.int8)
    bI0 = (rng.random(N) > 0.5).astype(np.int8)
    bQ1 = (rng.random(N) > 0.5).astype(np.int8)
    bQ0 = (rng.random(N) > 0.5).astype(np.int8)

    sI = bits2pam_gray(bI1, bI0, d)
    sQ = bits2pam_gray(bQ1, bQ0, d)
    s = sI + 1j * sQ

    n = rng.normal(0, sigma, N) + 1j * rng.normal(0, sigma, N)
    r = s + n

    # slice I and Q independently
    _, bI1h, bI0h = pam_gray_slice(np.real(r), d)
    _, bQ1h, bQ0h = pam_gray_slice(np.imag(r), d)

    sym_err = (bI1h != bI1) | (bI0h != bI0) | (bQ1h != bQ1) | (bQ0h != bQ0)
    ser = np.mean(sym_err)

    ber = np.mean(np.concatenate([
        (bI1h != bI1), (bI0h != bI0), (bQ1h != bQ1), (bQ0h != bQ0)
    ]))
    return ser, ber

# -----------------------------
# Main: run all parts + plots
# -----------------------------
def main():
    Eb = 1.0
    snr_db = np.arange(0, 14 + 1e-9, 2)  # 0 to 14 in 2 dB steps
    snr_lin = 10**(snr_db / 10)
    sigma2 = Eb / snr_lin

    # (a) Theoretical P_E
    pe2 = pe_bpsk(Eb, sigma2)
    pe4 = pe_qpsk(Eb, sigma2)
    pe16 = pe_square_mqam(Eb, sigma2, 16)

    # Fig 1.1
    plt.figure()
    plt.plot(snr_db, np.log10(pe2), marker='o', label='2-PAM / BPSK (theory)')
    plt.plot(snr_db, np.log10(pe4), marker='o', label='4-QAM / QPSK (theory)')
    plt.plot(snr_db, np.log10(pe16), marker='o', label='16-QAM (theory)')
    plt.xlabel(r"SNR (dB) = $10\log_{10}(E_B/\sigma^2)$")
    plt.ylabel(r"$\log_{10}(P_E)$")
    plt.title("Fig 1.1: Theoretical Symbol Error Probability")
    plt.grid(True)
    plt.legend()
    plt.savefig("figures/Fig1_1_PE_AWGN.png", dpi=300, bbox_inches="tight")

    # (b) QPSK bounds
    ub_all = np.array([qpsk_union_bound_all_pairs(Eb, s2) for s2 in sigma2])
    ub_nn = np.array([qpsk_union_bound_nearest(Eb, s2) for s2 in sigma2])
    ub_nn_ch = np.array([qpsk_union_bound_nearest_chernoff(Eb, s2) for s2 in sigma2])

    # (c) simulate SER for QPSK
    ser4 = np.zeros_like(snr_db, dtype=float)
    ber4 = np.zeros_like(snr_db, dtype=float)
    for i, s2 in enumerate(sigma2):
        ser4[i], ber4[i] = simulate_qpsk_ser_ber(Eb, s2, N=100_000, seed=1234 + i)

    # Fig 1.2
    plt.figure()
    plt.plot(snr_db, np.log10(pe4), marker='o', label='Accurate $P_E$ (theory)')
    plt.plot(snr_db, np.log10(ub_all), marker='o', label='Union bound (all pairs)')
    plt.plot(snr_db, np.log10(ub_nn), marker='o', label='Union bound (nearest neigh.)')
    plt.plot(snr_db, np.log10(ub_nn_ch), marker='o', label='Nearest neigh. + Chernoff')
    plt.plot(snr_db, np.log10(ser4), marker='s', label='Simulated SER (N=1e5)')
    plt.xlabel(r"SNR (dB) = $10\log_{10}(E_B/\sigma^2)$")
    plt.ylabel(r"$\log_{10}(P)$")
    plt.title("Fig 1.2: QPSK $P_E$ (theory), bounds, and simulated SER")
    plt.grid(True)
    plt.legend()
    plt.savefig("figures/Fig1_2_QPSK_Bounds_SER.png", dpi=300, bbox_inches="tight")

    # (d) simulate SER for 16-QAM
    ser16 = np.zeros_like(snr_db, dtype=float)
    ber16 = np.zeros_like(snr_db, dtype=float)
    for i, s2 in enumerate(sigma2):
        ser16[i], ber16[i] = simulate_16qam_ser_ber(Eb, s2, N=100_000, seed=4321 + i)

    # (e) nearest-neighbour union bound for 16-QAM
    # For square M-QAM, nearest neighbours per symbol = 4 (interior), fewer on edges; average NN count:
    # average nearest neighbours = 4*(1 - 1/sqrt(M)) approximately; for 16-QAM => 4*(1-1/4)=3
    # Pairwise P(i->j) = Q(d_min/(2σ)), with d_min = 2d (spacing)
    M = 16
    k = int(np.log2(M))
    Es = k * Eb
    d = np.sqrt(Es / 10.0)  # since Es=10 d^2 for 16-QAM
    dmin = 2 * d
    sigma = np.sqrt(sigma2)
    p_pair_nn = Q(dmin / (2 * sigma))
    avg_nn = 3.0
    ub16_nn = avg_nn * p_pair_nn

    # Fig 1.3
    plt.figure()
    plt.plot(snr_db, np.log10(pe16), marker='o', label='Accurate $P_E$ (theory)')
    plt.plot(snr_db, np.log10(ub16_nn), marker='o', label='Union bound (nearest neigh.)')
    plt.plot(snr_db, np.log10(ser16), marker='s', label='Simulated SER (N=1e5)')
    plt.xlabel(r"SNR (dB) = $10\log_{10}(E_B/\sigma^2)$")
    plt.ylabel(r"$\log_{10}(P)$")
    plt.title("Fig 1.3: 16-QAM theory, nearest-neighbour bound, and simulated SER")
    plt.grid(True)
    plt.legend()
    plt.savefig("figures/Fig1_3_16QAM_SER_Bounds.png", dpi=300, bbox_inches="tight")

    # Bonus Fig 1.4: SER & BER for QPSK and 16-QAM
    plt.figure()
    plt.plot(snr_db, np.log10(ser4), marker='o', label='QPSK SER (sim)')
    plt.plot(snr_db, np.log10(ber4), marker='o', label='QPSK BER (Gray, sim)')
    plt.plot(snr_db, np.log10(ser16), marker='s', label='16-QAM SER (sim)')
    plt.plot(snr_db, np.log10(ber16), marker='s', label='16-QAM BER (Gray, sim)')
    plt.xlabel(r"SNR (dB) = $10\log_{10}(E_B/\sigma^2)$")
    plt.ylabel(r"$\log_{10}(P)$")
    plt.title("Fig 1.4: SER and BER using Gray mapping (simulation)")
    plt.grid(True)
    plt.legend()
    plt.savefig("figures/Fig1_4_SER_BER_Gray.png", dpi=300, bbox_inches="tight")

    plt.show()

if __name__ == "__main__":
    main()
