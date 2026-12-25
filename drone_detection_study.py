#!/usr/bin/env python3
"""
drone_detection_study.py
========================
Focused engineering feasibility study: distributed passive RF detection of a
DJI-Mini-2-class drone in an urban area, with four receivers and an 8 s
observation window.

What it answers (printed at the end, saved to summary.txt):
  Q1  How accurately do we estimate the receiver noise + interference PSD?
  Q2  How much does whitening improve matched-filter detection?
  Q3  How much range do 8 accumulated bursts give over single bursts?
  Q4  How much do three more receivers add?
  Q5  Does constant-velocity track-before-detect (CV-TBD) add detection beyond
      simply accumulating the four receivers' evidence?
  Q6  How sensitive is all this to the false-alarm requirement (1e-2 vs 1e-3)?
  Q7  What prevents reading these as validated real-world ranges?

Structure
---------
  1  Configuration classes (every important parameter, tagged [DS] datasheet,
     [AS] assumption)
  2  Waveform: synthetic DroneID-like OFDM burst (ASSUMPTION, not DJI's signal)
  3  RF chain at waveform level (Friis cascade + Rapp LNA + attenuator + SDR/ADC)
  4  Noise and interference: kTB, cascaded NF, complex AWGN, intermittent Wi-Fi,
     true PSD, Welch PSD estimate from noise-only windows
  5  Matched filter with three normalizations: ideal PSD, Welch PSD, no whitening
  6  Fast statistic-level model of the correlation surface (for the big Monte
     Carlo), validated against the full I/Q chain
  7  Network simulation: CV trajectories, propagation, five detection methods,
     TDOA grid fusion, CV-TBD by dynamic programming
  8  Experiments, figures, CSV export and the engineering summary

Run
---
Spyder: open, set RUN.mode below ("quick" for a first look, "accurate" for
final numbers), press F5. Figures appear in the Plots pane.
Command line:  python drone_detection_study.py [--accurate] [--save]

Typical run time: quick about 1 minute, accurate about 5 minutes.

Nothing here is a measurement. The waveform is synthetic and the DroneID EIRP
is hypothetical; detection ranges are model outputs for comparing designs.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np
from scipy import stats
import matplotlib
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Spyder / IPython: make plt.show() display even if an earlier script left the
# console on the non-interactive Agg backend.
# ----------------------------------------------------------------------------
_NON_INTERACTIVE = {"agg", "pdf", "ps", "svg", "cairo", "template"}


def _ensure_plot_backend():
    try:
        from IPython import get_ipython
        ip = get_ipython()
    except Exception:
        ip = None
    if ip is None or matplotlib.get_backend().lower() not in _NON_INTERACTIVE:
        return
    try:
        ip.run_line_magic("matplotlib", "inline")
    except Exception:
        try:
            plt.switch_backend("module://matplotlib_inline.backend_inline")
        except Exception:
            pass


_ensure_plot_backend()

C0 = 299_792_458.0        # speed of light (m/s)
K_B = 1.380649e-23        # Boltzmann constant (J/K)
T0 = 290.0                # reference temperature (K)


# ============================================================================
# 1  CONFIGURATION   [DS] = datasheet value, [AS] = assumption
# ============================================================================
@dataclass
class RunConfig:
    mode: str = "quick"              # "quick" (first look) or "accurate" (final results)
    seed: int = 2026                 # every random draw derives from this seed
    save_figures: bool = False       # also write PNGs into outdir
    save_csv: bool = True            # write numerical results as CSV into outdir
    outdir: str = "study_output"

    def pick(self, quick, accurate):
        return quick if self.mode == "quick" else accurate


@dataclass
class Hardware:
    """Selected parts. Attribute names are used by rx_chain()."""
    ant_gain_dbi: float = 5.0        # [DS] L-com HGV-2458-05U at 2.4 GHz
    bpf_il_db: float = 0.7           # [DS] Mini-Circuits ZVBP-2450-S+ insertion loss
    bpf_rej_db: float = 29.5         # [DS] its rejection at the blocker offset used here
    lna_gain_db: float = 21.0        # [DS] Mini-Circuits ZX60-83LN-S+ gain at 2.4 GHz
    lna_nf_db: float = 1.40          # [AS] back-solved so the BPF-first cascade = 2.30 dB (design value)
    lna_op1db_dbm: float = 20.7      # [DS] output 1 dB compression point
    lna_rapp_p: float = 2.0          # [AS] Rapp AM-AM smoothness
    att_il_db: float = 1.6           # [DS] Analog Devices HMC624A minimum loss
    att_max_db: float = 31.5         # [DS]
    att_step_db: float = 0.5         # [DS]
    sdr_nf_db: float = 8.0           # [AS] Ettus B205mini-i noise figure
    sdr_max_in_dbm: float = -15.0    # [DS] maximum RF input
    sdr_margin_db: float = 6.0       # [AS] controller keeps the SDR input this far below the rating
    adc_bits: int = 12               # [DS]
    adc_osr: int = 8                 # [AS] decimation gain of the ADC (~0.5 bit per octave)
    sdr_gain_max_db: float = 73.0    # [DS] approximate
    sdr_fs0_dbm: float = -10.0       # [AS] SDR input for 0 dBFS at 0 dB gain
    agc_target_dbfs: float = -15.0   # [AS] AGC operating level (headroom for OFDM peaks)
    rx_nf_spread_db: float = 0.3     # [AS] receiver-to-receiver noise-figure spread (1 sigma)


@dataclass
class Waveform:
    fs: float = 15.36e6              # [AS] capture / processing rate (DroneID-like numerology)
    fc: float = 2.4415e9             # [AS] 2.4 GHz reference channel
    eirp_dbm: float = 0.0            # [AS] HYPOTHETICAL DroneID EIRP, not a DJI figure


@dataclass
class Propagation:
    pl_exponent: float = 2.8         # [AS] urban log-distance exponent, 1 m free-space reference
    p_nlos: float = 0.25             # [AS] chance a receiver-drone link is NLOS in a burst
    nlos_loss_db: float = 12.0       # [AS] extra NLOS attenuation
    nlos_excess_m: tuple = (20.0, 80.0)   # [AS] NLOS excess path (biases TDOA)
    sync_err_ns: float = 10.0        # [AS] receiver timing error (1 sigma)
    cfo_max_hz: float = 4e3          # [AS] residual CFO after coarse correction


@dataclass
class Interference:
    """Moderate intermittent in-band Wi-Fi [AS]. Power = whole 20 MHz channel at the antenna port."""
    median_dbm: float = -65.0
    sigma_db: float = 6.0            # site-to-site spread
    duty: tuple = (0.15, 0.35)       # busy fraction, drawn per site
    frame_us: tuple = (60.0, 400.0)  # frame lengths
    occupied_hz: float = 16.6e6
    max_offset_hz: float = 15e6      # Wi-Fi channel centre relative to the burst centre
    # the single representative site used for the PSD / whitening / validation studies
    study_dbm: float = -65.0
    study_offset_hz: float = 8e6     # covers about half of the burst band
    study_duty: float = 0.25


@dataclass
class Network:
    rx_xy: np.ndarray = field(default_factory=lambda: np.array(
        [[250.0, 0.0], [0.0, 400.0], [0.0, -400.0], [-250.0, 0.0]]))  # four receivers (m)
    grid_x: np.ndarray = field(default_factory=lambda: np.arange(300.0, 3301.0, 50.0))
    grid_y: np.ndarray = field(default_factory=lambda: np.arange(-700.0, 701.0, 50.0))
    ref_rx: int = 0                  # receiver used by the single-receiver methods A and B

    @property
    def cell_m(self):
        return float(self.grid_x[1] - self.grid_x[0])


@dataclass
class Detection:
    K: int = 8                       # bursts in the 8 s observation window
    dt: float = 1.0                  # s between bursts (burst interval, [AS])
    W: int = 256                     # delay search span (samples) per burst
    U: int = 2                       # correlation interpolation (sub-sample timing)
    cfo_bins: tuple = (-4e3, -2e3, 0.0, 2e3, 4e3)
    pfa: tuple = (1e-2, 1e-3)        # false-alarm probability per 8 s decision
    welch_seg: int = 256             # Welch segment length (samples)
    train_len: int = 16384           # noise-only samples just before each window, for the PSD (1.07 ms)


@dataclass
class Motion:
    speed_mps: tuple = (3.0, 16.0)   # [AS] Mini-2-class speeds; one constant speed per trajectory
    tbd_vmax: float = 16.0           # CV-TBD velocity hypotheses up to this speed
    tbd_vstep: float = 4.0           # velocity hypothesis spacing (m/s): end-point error < 0.3 cell


@dataclass
class MonteCarlo:
    ranges_m: tuple = tuple(range(750, 2751, 125))   # Pd falls over a few hundred metres: fine steps
    n_cal: tuple = (700, 4000)       # (quick, accurate) noise-only trials to set thresholds
    n_eval: tuple = (300, 2000)      # held-out noise-only trials to check false alarms
    n_trials: tuple = (40, 150)      # drone-present trials per range
    n_psd: tuple = (100, 300)        # PSD-estimation repetitions
    n_white_null: tuple = (500, 2000)
    n_white_sig: tuple = (60, 250)   # per SNR point
    n_valid: tuple = (200, 600)      # full I/Q noise-only windows per validation case


RUN = RunConfig()
HW, WF, PROP, INTF, NET, DET, MOT, MC = (Hardware(), Waveform(), Propagation(), Interference(),
                                         Network(), Detection(), Motion(), MonteCarlo())

FS = WF.fs
KTB_DBM = -174.0 + 10 * np.log10(FS)     # thermal noise in the capture bandwidth (dBm)
ZC_HALF_BW = 300 * FS / 1024             # sync-symbol band edge (Hz): 600 subcarriers x 15 kHz

# colours
NAVY, BLUE, LBLUE, ORANGE, DORANGE = "#0E1A2B", "#1D5FD6", "#8DB5F5", "#E8772E", "#B4530F"
GREY, LGREY, BG, INK = "#6B7689", "#C9D3E0", "#F5F7FA", "#4A5568"
METHODS = {
    "A": ("A  1 rx, strongest single burst", GREY, "o-"),
    "B": ("B  1 rx, 8 bursts accumulated", DORANGE, "d--"),
    "C": ("C  4 rx, independent OR", LBLUE, "s-"),
    "D": ("D  4 rx, accumulated, no spatial model", BLUE, "^-"),
    "E": ("E  4 rx, TDOA grid + CV-TBD", NAVY, "P-"),
}


# ============================================================================
# small helpers
# ============================================================================
def db2lin(x):
    return 10.0 ** (np.asarray(x) / 10.0)


def lin2db(x):
    return 10.0 * np.log10(np.maximum(np.asarray(x, dtype=float), 1e-30))


def pwr(x):
    """Mean power in mW: samples are scaled so |x|^2 is in mW."""
    return float(np.mean(np.abs(x) ** 2)) if np.size(x) else 0.0


def cnoise(rng, n, p_mw):
    """Circular complex white Gaussian noise of power p_mw."""
    return np.sqrt(p_mw / 2.0) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


def upsample(x, os_):
    if os_ == 1:
        return x
    n = len(x)
    X = np.fft.fft(x)
    Xp = np.zeros(n * os_, complex)
    Xp[: n // 2] = X[: n // 2]
    Xp[-n // 2:] = X[-n // 2:]
    return np.fft.ifft(Xp) * os_


def decimate(x, os_):
    if os_ == 1:
        return x
    n = len(x) // os_
    X = np.fft.fft(x)
    return np.fft.ifft(np.concatenate([X[: n // 2], X[-n // 2:]])) / os_


def split_band(y, os_):
    if os_ == 1:
        return y, np.zeros_like(y)
    f = np.fft.fftfreq(len(y))
    yin = np.fft.ifft(np.fft.fft(y) * (np.abs(f) < 0.5 / os_))
    return yin, y - yin


def wilson(k, n, z=1.96):
    """95 % Wilson confidence interval of a proportion."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def err_bars(v, lo, hi):
    """Non-negative asymmetric error bars (nan -> 0)."""
    v, lo, hi = (np.asarray(z, float) for z in (v, lo, hi))
    return [np.clip(np.nan_to_num(v - lo), 0, None), np.clip(np.nan_to_num(hi - v), 0, None)]


def shift2d(A, dx, dy, fill=-np.inf):
    """out[i, j] = A[i - dx, j - dy]  (value at p comes from p - delta)."""
    out = np.full_like(A, fill)
    nx, ny = A.shape
    out[max(dx, 0): nx + min(dx, 0), max(dy, 0): ny + min(dy, 0)] = \
        A[max(-dx, 0): nx + min(-dx, 0), max(-dy, 0): ny + min(-dy, 0)]
    return out


def system_nf_db(hw: Hardware, order="bpf_first"):
    """Friis: F = F1 + (F2-1)/G1 + (F3-1)/(G1 G2) + ...  (linear units)."""
    st = stage_list(hw, order)
    g, F = 1.0, 0.0
    for i, (_, gdb, nf) in enumerate(st):
        F += db2lin(nf) if i == 0 else (db2lin(nf) - 1) / g
        g *= db2lin(gdb)
    return float(lin2db(F))


def stage_list(hw: Hardware, order="bpf_first"):
    bpf = ("BPF", -hw.bpf_il_db, hw.bpf_il_db)          # passive: NF = loss
    lna = ("LNA", hw.lna_gain_db, hw.lna_nf_db)
    att = ("Attenuator", -hw.att_il_db, hw.att_il_db)
    sdr = ("SDR", 0.0, hw.sdr_nf_db)
    return [bpf, lna, att, sdr] if order == "bpf_first" else [lna, bpf, att, sdr]


def path_loss_db(d):
    """Log-distance path loss with a 1 m free-space reference."""
    return 20 * np.log10(4 * np.pi * WF.fc / C0) + 10 * PROP.pl_exponent * np.log10(np.maximum(d, 1.0))


# ============================================================================
# 2  WAVEFORM: synthetic DroneID-like OFDM burst  (ASSUMPTION)
# ============================================================================
class DroneIDLike:
    """9 OFDM symbols (1024-FFT, 72-sample CP) at 15.36 MS/s, 600 used subcarriers,
    Zadoff-Chu sync in symbols 4 and 6 (roots 600 and 147), as in public descriptions."""
    NFFT, CP, NSYM, ZC_SYMS, ZC_ROOTS, NZC = 1024, 72, 9, (3, 5), (600, 147), 601

    def __init__(self):
        self.sym_len = self.NFFT + self.CP
        self.zc_t = [self._ofdm(self._zc(u)) for u in self.ZC_ROOTS]
        self.ts = self.ZC_SYMS[0] * self.sym_len + self.CP       # first sync body in the burst
        self.off2 = (self.ZC_SYMS[1] - self.ZC_SYMS[0]) * self.sym_len
        self.span = self.off2 + self.NFFT                        # template span (samples)
        self.length = self.NSYM * self.sym_len
        self.E = float(np.sum(np.abs(self.zc_t[0]) ** 2))       # energy of one sync symbol

    def _zc(self, u):
        n = np.arange(self.NZC)
        return np.exp(-1j * np.pi * u * n * (n + 1) / self.NZC)

    def _ofdm(self, X601):
        X = np.zeros(self.NFFT, complex)
        X[np.arange(-300, 301) % self.NFFT] = X601
        X[0] = 0.0
        return np.fft.ifft(X) * self.NFFT / np.sqrt(600.0)       # unit average power

    def burst(self, rng):
        syms = []
        for i in range(self.NSYM):
            if i in self.ZC_SYMS:
                body = self.zc_t[self.ZC_SYMS.index(i)]
            else:
                body = self._ofdm((rng.choice([-1, 1], 601) + 1j * rng.choice([-1, 1], 601)) / np.sqrt(2))
            syms.append(np.concatenate([body[-self.CP:], body]))
        return np.concatenate(syms)

    def window(self, rng, delay, L=4096):
        """L samples in which the first sync body starts at integer sample `delay`."""
        b = self.burst(rng)
        return b[self.ts - delay: self.ts - delay + L]


WFM = DroneIDLike()


# ============================================================================
# 3  RF CHAIN at waveform level (used for the hardware study and the validation)
# ============================================================================
class Rapp:
    """Memoryless AM-AM LNA model calibrated to the datasheet OP1dB."""

    def __init__(self, gain_db, op1db_dbm, p):
        self.G = 10 ** (gain_db / 20)
        self.p = p
        x1 = (10 ** (p / 10) - 1) ** (1 / (2 * p))
        self.As = np.sqrt(db2lin(op1db_dbm)) / (x1 * 10 ** (-1 / 20))

    def __call__(self, x):
        u = self.G * np.abs(x) / self.As
        return self.G * x / (1 + u ** (2 * self.p)) ** (1 / (2 * self.p))

    def small_signal_gain(self, r):
        """Gain a weak signal sees when riding on envelope r (blocker desensitization)."""
        u = self.G * r / self.As
        fp = self.G * (1 + u ** (2 * self.p)) ** (-1 - 1 / (2 * self.p))
        fr = self.G * (1 + u ** (2 * self.p)) ** (-1 / (2 * self.p))
        return float(np.sqrt(np.mean((fp ** 2 + fr ** 2) / 2)))


def rx_chain(sig, rng, hw, order="bpf_first", os_=1, intf=None, oob=None, adj_mw=0.0, trace=False):
    """Antenna port -> BPF/LNA (either order) -> attenuator (rule-based controller) -> SDR/ADC.
    Each stage adds its own noise (kTB(F-1) referred to its input), so the output noise is
    the Friis cascade. Returns ADC samples in input-referred units, a per-stage log, info."""
    n = len(sig)
    kTB = K_B * T0 * FS * 1e3

    def band_noise(p):
        return upsample(cnoise(rng, n // os_, p), os_)

    comp = {"sig": sig.astype(complex), "noise": band_noise(kTB),
            "intf": np.zeros(n, complex) if intf is None else intf.astype(complex)}
    x_in = comp["sig"] + comp["noise"] + comp["intf"]
    x_oob = np.zeros(n, complex) if oob is None else oob.astype(complex)
    adj = float(adj_mw)
    log, info = [], {"att_extra_db": 0.0, "lna_out_dbm": None, "desense_db": 0.0}

    def record(name):
        if trace:
            dist = x_in - comp["sig"] - comp["noise"] - comp["intf"]
            s, nn = pwr(comp["sig"]), pwr(comp["noise"]) + pwr(dist)
            log.append(dict(stage=name, sig=float(lin2db(s)), noise=float(lin2db(nn)),
                            snr=float(lin2db(s) - lin2db(nn))))

    def passive(il_db, oob_db):
        nonlocal x_in, x_oob, adj
        g = 10 ** (-il_db / 20)
        add = band_noise(kTB * (1 - g ** 2))          # matched loss at T0: output noise stays kTB
        for k in comp:
            comp[k] = comp[k] * g
        comp["noise"] = comp["noise"] + add
        x_in = x_in * g + add
        x_oob = x_oob * 10 ** (-oob_db / 20)
        adj *= g ** 2

    def lna():
        nonlocal x_in, x_oob, adj
        add = band_noise(kTB * (db2lin(hw.lna_nf_db) - 1))
        comp["noise"] = comp["noise"] + add
        x_in = x_in + add
        amp = Rapp(hw.lna_gain_db, hw.lna_op1db_dbm, hw.lna_rapp_p)
        xt = x_in + x_oob
        y = amp(xt)
        g_s = amp.small_signal_gain(np.abs(xt - comp["sig"]))
        for k in comp:
            comp[k] = comp[k] * g_s
        x_in, x_oob = split_band(y, os_)
        adj *= amp.G ** 2
        info["lna_out_dbm"] = float(lin2db(pwr(y) + adj))
        info["desense_db"] = float(20 * np.log10(amp.G / g_s))

    record("Antenna")
    for st in (["bpf", "lna"] if order == "bpf_first" else ["lna", "bpf"]):
        if st == "bpf":
            passive(hw.bpf_il_db, hw.bpf_il_db + hw.bpf_rej_db)
            record("BPF")
        else:
            lna()
            record("LNA")
    # controller: keep the SDR input sdr_margin_db below its rating, in 0.5 dB steps
    p_sdr = lin2db(pwr(x_in) + pwr(x_oob) + adj) - hw.att_il_db
    extra = float(np.clip(np.ceil((p_sdr - (hw.sdr_max_in_dbm - hw.sdr_margin_db)) / hw.att_step_db)
                          * hw.att_step_db, 0, hw.att_max_db))
    info["att_extra_db"] = extra
    passive(hw.att_il_db + extra, hw.att_il_db + extra)
    record("Attenuator")
    add = band_noise(kTB * (db2lin(hw.sdr_nf_db) - 1))
    comp["noise"] = comp["noise"] + add
    x_in = x_in + add
    if os_ > 1:
        x_in = decimate(x_in, os_)
        for k in comp:
            comp[k] = decimate(comp[k], os_)
    g_sdr = float(np.clip(np.round(hw.agc_target_dbfs - lin2db(pwr(x_in)) + hw.sdr_fs0_dbm), 0, hw.sdr_gain_max_db))
    fs_amp = np.sqrt(db2lin(hw.sdr_fs0_dbm - g_sdr))
    v = x_in / fs_amp
    lsb = 2.0 / 2 ** (hw.adc_bits + 0.5 * np.log2(hw.adc_osr))
    q = (np.round(np.clip(v.real, -1, 1 - lsb) / lsb) + 1j * np.round(np.clip(v.imag, -1, 1 - lsb) / lsb)) * lsb
    x_in = q * fs_amp
    record("SDR / ADC")
    return x_in, log, info


# ============================================================================
# 4  NOISE AND INTERFERENCE
#    thermal noise kTB, receiver noise from the cascaded NF, complex AWGN,
#    intermittent Wi-Fi, its TRUE time-averaged PSD and the Welch estimate
# ============================================================================
def noise_mw(nf_db):
    """Input-referred receiver noise in the capture band: kTB * F_sys."""
    return float(db2lin(KTB_DBM + nf_db))


def wifi_band(site):
    """Part of the Wi-Fi channel inside the capture band (Hz)."""
    lo = site["f_off"] - INTF.occupied_hz / 2
    hi = site["f_off"] + INTF.occupied_hz / 2
    return max(lo, -FS / 2), min(hi, FS / 2)


def wifi_window(rng, site, n, return_mask=False):
    """Intermittent Wi-Fi in the capture band: on/off frames (alternating renewal process)
    carrying band-limited noise-like OFDM. Returns (samples, average adjacent power outside the
    capture band in mW, used only for the SDR overload check[, frame-on mask])."""
    lo, hi = wifi_band(site)
    in_frac = max(0.0, hi - lo) / INTF.occupied_hz
    mask = np.zeros(n, bool)
    mean_on = 0.5 * (INTF.frame_us[0] + INTF.frame_us[1]) * 1e-6
    mean_off = mean_on * (1 - site["duty"]) / max(site["duty"], 1e-6)
    on = rng.random() < site["duty"]
    t = -rng.uniform(0, mean_on + mean_off) * FS
    while t < n:
        dur = (rng.uniform(*INTF.frame_us) * 1e-6 if on else rng.exponential(mean_off)) * FS
        if on:
            a, b = int(max(t, 0)), int(min(t + dur, n))
            if b > a:
                mask[a:b] = True
        t += dur
        on = not on
    p_tot = float(db2lin(site["p_dbm"]))
    adj = p_tot * (1 - in_frac) * mask.mean()
    if in_frac <= 0 or not mask.any():
        out = np.zeros(n, complex)
    else:
        f = np.fft.fftfreq(n, 1 / FS)
        w = np.fft.ifft(np.fft.fft(cnoise(rng, n, 1.0)) * ((f >= lo) & (f <= hi)))
        out = w * np.sqrt(p_tot * in_frac / max(pwr(w), 1e-30)) * mask
    return (out, adj, mask) if return_mask else (out, adj)


def true_psd(fgrid, nmw, site, occupancy=None):
    """Known noise-plus-interference PSD (per-sample density, mW) on a normalized frequency
    grid: flat receiver noise + Wi-Fi density x the fraction of time a frame is on. With
    occupancy=None that fraction is the long-run duty (time-averaged PSD); given the frame
    occupancy of one window it is that window's true PSD. The drone signal is never included."""
    psd = np.full(len(fgrid), nmw)
    if site is not None:
        lo, hi = wifi_band(site)
        on = (fgrid * FS >= lo) & (fgrid * FS <= hi)
        occ = site["duty"] if occupancy is None else occupancy
        psd[on] += occ * db2lin(site["p_dbm"]) * FS / INTF.occupied_hz
    return psd


def welch_psd(x, seg=256):
    """Welch estimate (Hann, 50 % overlap) as per-sample density on fftfreq(seg)."""
    hop = seg // 2
    nseg = (len(x) - seg) // hop + 1
    idx = np.arange(seg)[None, :] + hop * np.arange(nseg)[:, None]
    win = np.hanning(seg)
    p = np.mean(np.abs(np.fft.fft(x[idx] * win, axis=1)) ** 2, axis=0) / np.sum(win ** 2)
    return np.fft.fftfreq(seg), p


def psd_on_grid(f_seg, p_seg, fgrid):
    o = np.argsort(f_seg)
    p = np.interp(fgrid, f_seg[o], p_seg[o])
    return np.maximum(p, 1e-3 * np.median(p))


def study_site():
    return dict(p_dbm=INTF.study_dbm, f_off=INTF.study_offset_hz, duty=INTF.study_duty)


# ============================================================================
# 5  MATCHED FILTER with a chosen noise model (ideal / Welch / none)
# ============================================================================
class MatchedFilter:
    """
    Correlates against the two known sync symbols, weighted by 1/PSD (whitening):

        C_j(tau, nu) = IFFT{ R_nu(f) Z_j*(f) / P(f) },   S = sum_j |C_j|^2 / Var(C_j)

    Var(C_j) = (1/nfft) sum_f psd(f) |Z_j(f)|^2 / P(f)^2 under the ASSUMED PSD, so under
    that PSD each S cell is Gamma(2,1) when no drone is present. Local normalization:
    each cell is also divided by rho = energy of the received window after the same
    filter |w|^2 (over the template span) / the energy the assumed PSD predicts, i.e. the
    ratio of the actual to the assumed noise variance of C (a cell-averaging CFAR). A window
    hit by a Wi-Fi frame (rho > 1) is scaled down, a quiet window at a site whose averaged
    PSD includes Wi-Fi (rho < 1) is scaled up, and S stays near Gamma(2,1) in both.
    'No whitening' is the same filter with a flat PSD at the measured total power.
    """

    def __init__(self, W=256, U=1, cfo_bins=(0.0,), L=4096, nfft=8192, guard=True):
        self.W, self.U, self.L, self.nfft, self.guard = W, U, L, nfft, guard
        n = np.arange(L)
        self.ph = np.exp(-2j * np.pi * np.asarray(cfo_bins)[:, None] * n[None, :] / FS)
        self.Z, self.starts = [], [0, WFM.off2]
        for zt, st in zip(WFM.zc_t, self.starts):
            z = np.zeros(nfft, complex)
            z[st: st + WFM.NFFT] = zt
            self.Z.append(np.fft.fft(z))
        self.f = np.fft.fftfreq(nfft)
        self.mask = (np.abs(self.f) < 0.5 * (601 / 1024 + 0.02)).astype(float)
        self.G = 32
        self.n_cells = W * len(cfo_bins)

    def _interp(self, c):
        if self.U == 1:
            return c[:, self.G: self.G + self.W]
        m = c.shape[1]
        X = np.fft.fft(c, axis=1)
        Xp = np.zeros((c.shape[0], m * self.U), complex)
        Xp[:, : m // 2] = X[:, : m // 2]
        Xp[:, -m // 2:] = X[:, -m // 2:]
        return (np.fft.ifft(Xp, axis=1) * self.U)[:, self.G * self.U: (self.G + self.W) * self.U]

    def __call__(self, r, psd):
        r = r[: self.L]
        P = self.L * psd                                  # expected |FFT bin|^2 of the window
        w = self.mask / P
        R = np.fft.fft(r[None, :] * self.ph, self.nfft, axis=1)
        if self.guard:
            rw = np.fft.ifft(np.fft.fft(r, self.nfft) * w * self.L * np.median(psd))   # scaled for numerics
            e_exp = np.sum(psd * (w * self.L * np.median(psd)) ** 2) / self.nfft   # per sample
            cs = np.concatenate([[0.0], np.cumsum(np.abs(rw) ** 2)])
        tau = np.arange(-self.G, self.W + self.G)
        S = 0.0
        for Z, st in zip(self.Z, self.starts):
            var = np.sum(np.abs(Z) ** 2 * w ** 2 * P) / (self.nfft * self.L)
            c = np.fft.ifft(R * np.conj(Z) * w, axis=1)
            seg = np.concatenate([c[:, -self.G:], c[:, : self.W + self.G]], axis=1)
            norm = var
            if self.guard:
                a = np.clip(tau + st, 0, self.nfft - WFM.NFFT)
                rho = ((cs[a + WFM.NFFT] - cs[a]) / (WFM.NFFT * e_exp))[self.G: self.G + self.W]
                if self.U > 1:
                    rho = np.repeat(rho, self.U)
                norm = var * np.maximum(rho, 1e-3)
            S = S + np.abs(self._interp(seg)) ** 2 / norm
        return S.max(axis=0)


# ============================================================================
# 6  FAST STATISTIC-LEVEL MODEL of one receiver's correlation surface
# ============================================================================
class FastCorr:
    """
    Draws the matched-filter output directly from its distribution instead of
    simulating I/Q: complex Gaussian noise, band-limited along delay (the sync band)
    and correlated across CFO bins exactly as the real filter's noise is, plus the
    signal term  alpha * sqrt(E*SNR) * rho(CFO error) * psi(delay error).
    Wi-Fi enters through two scalars per receiver and burst (wifi_effect): alpha
    (signal kept after whitening) and sigma (noise scaling). Validated in section 8.
    """

    def __init__(self, W=256, U=2, cfo_bins=DET.cfo_bins):
        self.W, self.U, self.M = W, U, W * U
        self.bins = np.asarray(cfo_bins, float)
        f = np.fft.fftfreq(self.M)
        self.mask = np.abs(f) < 0.5 * (600 / 1024) / U
        self.frac = self.mask.mean()
        # E[C(nu_i) C(nu_j)*] = rho(nu_j - nu_i): the same kernel (and phase) the signal sees
        R = self.rho(self.bins[None, :] - self.bins[:, None])
        self.Lc = np.linalg.cholesky(R + 1e-9 * np.eye(len(self.bins)))
        self.tau = np.arange(self.M) / U

    @staticmethod
    def rho(df, N=1024):
        """Coherent gain of one sync symbol for frequency error df: Dirichlet kernel."""
        x = np.pi * np.asarray(df, float) / FS
        den = N * np.sin(x)
        small = np.abs(den) < 1e-12
        mag = np.where(small, 1.0, np.sin(N * x) / np.where(small, 1.0, den))
        return mag * np.exp(1j * x * (N - 1))

    @staticmethod
    def psi(t):
        """Correlation of the sync symbol vs delay error t (samples): 600-subcarrier kernel."""
        w = 2 * np.pi * np.asarray(t, float) / 1024.0
        s = np.sin(w / 2)
        small = np.abs(s) < 1e-12
        D = np.where(small, 601.0, np.sin(601 * w / 2) / np.where(small, 1.0, s))
        return (D - 1) / 600.0

    def surfaces(self, rng, amps, tau0, cfo, sigma=None):
        """Per-receiver statistic S(tau) = max over CFO bins of |C1|^2 + |C2|^2. Shape (n_rx, W*U)."""
        n, nb = len(amps), len(self.bins)
        w = (rng.standard_normal((n, 2, nb, self.M)) + 1j * rng.standard_normal((n, 2, nb, self.M))) / np.sqrt(2)
        w = np.einsum("ij,rtjm->rtim", self.Lc, w)
        w = np.fft.ifft(np.fft.fft(w, axis=-1) * self.mask, axis=-1) / np.sqrt(self.frac)
        if sigma is not None:
            w = w * np.asarray(sigma)[:, None, None, None]
        if np.any(np.asarray(amps) > 0):
            sb = self.rho(cfo - self.bins)
            shape = self.psi(self.tau[None, :] - np.asarray(tau0)[:, None])
            ph = np.exp(2j * np.pi * rng.random((n, 2)))
            w = w + (np.asarray(amps)[:, None, None, None] * ph[:, :, None, None]
                     * sb[None, None, :, None] * shape[:, None, None, :])
        return (np.abs(w[:, 0]) ** 2 + np.abs(w[:, 1]) ** 2).max(axis=1)


def wifi_overlap(f_off):
    """Fraction of the sync band (+-4.5 MHz) covered by a Wi-Fi channel centred at f_off."""
    lo = max(f_off - INTF.occupied_hz / 2, -ZC_HALF_BW)
    hi = min(f_off + INTF.occupied_hz / 2, ZC_HALF_BW)
    return max(0.0, hi - lo) / (2 * ZC_HALF_BW)


def wifi_effect(f_ov, inr, occ_train, occ_burst):
    """
    Effect of one Wi-Fi channel on the whitened, locally normalized matched filter.
    A fraction f_ov of the sync band carries Wi-Fi with interference-to-noise ratio `inr`
    (per Hz) while a frame is on. The whitening PSD is the Welch estimate from the noise-only
    segment just before the burst, so in the Wi-Fi bins
        assumed PSD  p_bar = 1 + inr * occ_train    (frame occupancy of the training segment)
        actual PSD   p     = 1 + inr * occ_burst    (occupancy over the sync symbols)
    and 1 elsewhere. With weights 1/p_bar, A = mean(1/p_bar) and B = mean(p/p_bar^2), the
    filter's noise is B/A times what p_bar predicts; the local normalization divides that out,
    leaving unit noise and the signal amplitude factor  alpha = A / sqrt(B)  (1 = no loss).
    Cases: no frame anywhere -> 1; frame only in training -> the Wi-Fi bins are discarded
    needlessly (alpha^2 ~ 1 - f_ov); frame only during the burst -> unwhitened Wi-Fi swamps
    the filter; frame in both -> whitened.  Returns (alpha, sigma = 1).
    """
    if f_ov <= 0 or inr <= 0:
        return 1.0, 1.0
    pb = 1 + inr * occ_train
    p = 1 + inr * occ_burst
    A = (1 - f_ov) + f_ov / pb
    B = (1 - f_ov) + f_ov * p / pb ** 2
    return A / math.sqrt(B), 1.0


def frame_occupancy(rng, duty, t_train, t_burst):
    """Event-level version of the Wi-Fi on/off process (same statistics as wifi_window):
    fraction of the training segment [-t_train, 0] and of the burst [0, t_burst] with a frame on."""
    mean_on = 0.5 * (INTF.frame_us[0] + INTF.frame_us[1]) * 1e-6
    mean_off = mean_on * (1 - duty) / max(duty, 1e-6)
    on = rng.random() < duty
    t = -t_train - rng.uniform(0, mean_on + mean_off)
    o_t = o_b = 0.0
    while t < t_burst:
        dur = rng.uniform(*INTF.frame_us) * 1e-6 if on else rng.exponential(mean_off)
        if on:
            o_t += max(0.0, min(t + dur, 0.0) - max(t, -t_train))
            o_b += max(0.0, min(t + dur, t_burst) - max(t, 0.0))
        t += dur
        on = not on
    return o_t / t_train, o_b / t_burst


T_TRAIN = DET.train_len / FS
T_SPAN = WFM.span / FS


# ============================================================================
# 7  NETWORK SIMULATION: CV trajectories, five methods, TDOA grid, CV-TBD
# ============================================================================
class GridFusion:
    """Spatial evidence L_k(p) = max_tau sum_i S_i(tau + delta_i(p)), with delta_i(p) the
    TDOA predicted for candidate position p (in 1/U-sample units, sub-sample timing)."""

    def __init__(self, W, U):
        self.xs, self.ys = NET.grid_x, NET.grid_y
        X, Y = np.meshgrid(self.xs, self.ys, indexing="ij")
        rx = NET.rx_xy
        d = np.sqrt((X[..., None] - rx[:, 0]) ** 2 + (Y[..., None] - rx[:, 1]) ** 2)
        off = d / C0 * FS * U
        off -= off.min(axis=-1, keepdims=True)
        offi = np.round(off).astype(np.int32).reshape(-1, rx.shape[0])
        self.combos, inv = np.unique(offi, axis=0, return_inverse=True)
        self.inv = inv.ravel()
        self.maxoff = int(self.combos.max())
        self.M = W * U
        self.shape = X.shape

    def score(self, S):
        Sp = np.pad(S.astype(np.float32), ((0, 0), (0, self.maxoff)))
        acc = None
        for i in range(Sp.shape[0]):     # sliding-window view: row gathers instead of fancy indexing
            v = np.lib.stride_tricks.sliding_window_view(Sp[i], self.M)[self.combos[:, i]]
            acc = v if acc is None else acc + v
        return acc.max(axis=1)[self.inv].reshape(self.shape)

    def xy(self, i, j):
        return np.array([self.xs[i], self.ys[j]])


class CVTBD:
    """
    Constant-velocity track-before-detect by dynamic programming:

        V_k(p, v) = L_k(p) + V_{k-1}(p - v*dt, v),     V_0(p, v) = L_0(p)

    v runs over a grid of velocity hypotheses (|v| <= vmax, spacing vstep). Positions are
    rounded to the nearest cell along each straight path (the grid-quantization tolerance);
    there is no acceleration or manoeuvre model. Detection statistic: max over (p, v) of V_K.
    """

    def __init__(self, K, dt, cell):
        vs = np.arange(-MOT.tbd_vmax, MOT.tbd_vmax + 1e-9, MOT.tbd_vstep)
        self.v = [(vx, vy) for vx in vs for vy in vs if math.hypot(vx, vy) <= MOT.tbd_vmax + 1e-9]
        self.K = K
        # cell offset of the path at burst k relative to burst 0, and its per-step increment
        self.off = [[(int(round(vx * k * dt / cell)), int(round(vy * k * dt / cell))) for k in range(K)]
                    for vx, vy in self.v]

    def run(self, maps, keep=False):
        best, arg, acc = -np.inf, None, None
        for vi, offs in enumerate(self.off):
            V = maps[0].copy()
            for k in range(1, self.K):
                dx = offs[k][0] - offs[k - 1][0]
                dy = offs[k][1] - offs[k - 1][1]
                V = maps[k] + shift2d(V, dx, dy)
            m = float(V.max())
            if keep:
                acc = V if acc is None else np.maximum(acc, V)
            if m > best:
                best = m
                arg = (vi, np.unravel_index(np.argmax(V), V.shape))
        return best, arg, acc

    def path(self, arg):
        vi, (i, j) = arg
        offs = self.off[vi]
        return [(i - (offs[-1][0] - o[0]), j - (offs[-1][1] - o[1])) for o in offs]


class Network4:
    """Four receivers, one 8 s observation per trial. Every method in a trial sees the
    same bursts, propagation, Wi-Fi and noise realisations."""

    def __init__(self, with_wifi=True):
        self.fc = FastCorr(DET.W, DET.U)
        self.grid = GridFusion(DET.W, DET.U)
        self.tbd = CVTBD(DET.K, DET.dt, NET.cell_m)
        self.N = NET.rx_xy.shape[0]
        self.with_wifi = with_wifi
        self.nf0 = system_nf_db(HW, "bpf_first")

    def trajectory(self, rng, R):
        """Constant velocity: p_k = p_{k-1} + v dt, one speed and heading per trajectory."""
        p0 = np.array([R, rng.uniform(-200, 200)])
        hd = rng.uniform(0, 2 * np.pi)
        v = rng.uniform(*MOT.speed_mps) * np.array([np.cos(hd), np.sin(hd)])
        return p0[None, :] + v[None, :] * DET.dt * np.arange(DET.K)[:, None]

    def sites(self, rng):
        """Receiver-to-receiver variation: noise figure, Wi-Fi power, channel and duty."""
        nf = self.nf0 + HW.rx_nf_spread_db * rng.standard_normal(self.N)
        s = dict(nf=nf, noise=np.array([noise_mw(x) for x in nf]))
        if self.with_wifi:
            pw = INTF.median_dbm + INTF.sigma_db * rng.standard_normal(self.N)
            duty = rng.uniform(*INTF.duty, self.N)
            fov = np.array([wifi_overlap(rng.uniform(-INTF.max_offset_hz, INTF.max_offset_hz))
                            for _ in range(self.N)])
            inr = db2lin(pw) / INTF.occupied_hz / (s["noise"] / FS)   # Wi-Fi density / noise density
            s.update(fov=fov, inr=inr, duty=duty)
        return s

    def burst(self, rng, pos, s):
        alpha, sigma = np.ones(self.N), np.ones(self.N)
        if self.with_wifi:
            for i in range(self.N):
                alpha[i], sigma[i] = wifi_effect(s["fov"][i], s["inr"][i],
                                                 *frame_occupancy(rng, s["duty"][i], T_TRAIN, T_SPAN))
        if pos is None:
            return self.fc.surfaces(rng, np.zeros(self.N), np.zeros(self.N), 0.0, sigma)
        d = np.linalg.norm(NET.rx_xy - pos, axis=1)
        nlos = rng.random(self.N) < PROP.p_nlos
        exc = np.where(nlos, rng.uniform(*PROP.nlos_excess_m, self.N), 0.0)
        p_rx = WF.eirp_dbm + HW.ant_gain_dbi - path_loss_db(d) - np.where(nlos, PROP.nlos_loss_db, 0.0)
        snr = db2lin(p_rx) / s["noise"]                     # per-sample SNR, no interference
        amps = np.sqrt(WFM.E * snr) * alpha
        path = d + exc
        rel = (path - path.min()) / C0 * FS
        t0 = rng.uniform(16, DET.W - 16 - rel.max())
        tau0 = t0 + rel + rng.normal(0, PROP.sync_err_ns * 1e-9 * FS, self.N)
        return self.fc.surfaces(rng, amps, tau0, rng.uniform(-PROP.cfo_max_hz, PROP.cfo_max_hz), sigma)

    def trial(self, rng, R=None, keep=False):
        trk = self.trajectory(rng, R) if R is not None else None
        s = self.sites(rng)
        per_rx_max = np.zeros((DET.K, self.N))
        maps = []
        for k in range(DET.K):
            S = self.burst(rng, None if trk is None else trk[k], s)
            per_rx_max[k] = S.max(axis=1)
            maps.append(self.grid.score(S))
        stat_e, arg, acc = self.tbd.run(maps, keep=keep)
        ref = NET.ref_rx
        out = {
            "A": float(per_rx_max[:, ref].max()),        # strongest single burst, one receiver
            "B": float(per_rx_max[:, ref].sum()),        # temporal accumulation, one receiver
            "C": float(per_rx_max.max()),                # independent OR over 4 receivers x 8 bursts
            "D": float(per_rx_max.sum()),                # accumulate all receivers, no spatial model
            "E": stat_e,                                 # TDOA grid + CV-TBD
        }
        if trk is not None:
            cells = self.tbd.path(arg)
            est = self.grid.xy(*cells[-1])
            out["locE"] = float(np.linalg.norm(est - trk[-1]))
        if keep:
            out.update(maps=maps, acc=acc, track=trk, path=np.array([self.grid.xy(i, j) for i, j in self.tbd.path(arg)]))
        return out


# ============================================================================
# 8  EXPERIMENTS
# ============================================================================
def exp_hardware():
    """Friis cascade for both orders and an out-of-band blocker sweep at waveform level."""
    rng = np.random.default_rng(RUN.seed + 1)
    res = {"nf": {o: system_nf_db(HW, o) for o in ("bpf_first", "lna_first")}, "stages": {}}
    for o in ("bpf_first", "lna_first"):
        g, F, temps, cum = 1.0, 0.0, [], []
        for i, (name, gdb, nf) in enumerate(stage_list(HW, o)):
            c = db2lin(nf) if i == 0 else (db2lin(nf) - 1) / g
            temps.append(290.0 * (c - 1 if i == 0 else c))
            F += c
            g *= db2lin(gdb)
            cum.append(float(lin2db(F)))
        res["stages"][o] = (stage_list(HW, o), temps, cum)
    L, os_ = 4096, 4
    sig = upsample(WFM.window(rng, 200, L) * np.sqrt(db2lin(-110.0)), os_)
    t = np.arange(L * os_) / (FS * os_)
    df = FS * os_ / (L * os_)
    f_b = np.round(20e6 / df) * df                      # blocker on an exact bin (no leakage)
    sweep = np.arange(-40, 15.1, 2.5)
    rows = []
    for o in ("bpf_first", "lna_first"):
        for b in sweep:
            oob = np.sqrt(db2lin(b)) * np.exp(2j * np.pi * f_b * t)
            _, log, info = rx_chain(sig, rng, HW, o, os_=os_, oob=oob, trace=True)
            rows.append(dict(order=o, blocker_dbm=float(b), snr_loss_db=log[0]["snr"] - log[-1]["snr"],
                             lna_out_dbm=info["lna_out_dbm"], att_extra_db=info["att_extra_db"]))
    res["sweep"] = rows
    a = np.array([r["snr_loss_db"] for r in rows if r["order"] == "bpf_first"])
    b_ = np.array([r["snr_loss_db"] for r in rows if r["order"] == "lna_first"])
    res["cross_dbm"] = float(sweep[np.argmax(b_ > a)]) if np.any(b_ > a) else None
    return res


def exp_psd_and_whitening():
    """Section 1: PSD estimation quality and its effect on matched-filter detection."""
    rng = np.random.default_rng(RUN.seed + 2)
    nf = system_nf_db(HW, "bpf_first")
    nmw = noise_mw(nf)
    site = study_site()
    mf = MatchedFilter(W=DET.W, U=1, cfo_bins=(0.0,))
    tp = true_psd(mf.f, nmw, site)
    inband = mf.mask > 0
    lo, hi = wifi_band(site)
    wifi_bins = inband & (mf.f * FS >= lo) & (mf.f * FS <= hi)
    edge = 3 * FS / DET.welch_seg                       # +-3 Welch bins around the Wi-Fi band edges
    near_edge = (np.abs(mf.f * FS - lo) < edge) | (np.abs(mf.f * FS - hi) < edge)
    clean_bins = inband & ~wifi_bins & ~near_edge
    wifi_core = wifi_bins & ~near_edge

    def train(n):
        x = cnoise(rng, n, nmw) + wifi_window(rng, site, n)[0]
        f, p = welch_psd(x, DET.welch_seg)
        return psd_on_grid(f, p, mf.f), x

    # --- PSD estimation error vs training length ---------------------------------------------
    psd_rows, example = [], None
    for n_tr in (4096, 16384, 65536):
        errs = []
        for r in range(RUN.pick(*MC.n_psd)):
            est, _ = train(n_tr)
            errs.append(lin2db(est) - lin2db(tp))
            if n_tr == DET.train_len and r < 8:
                example = est if example is None else np.vstack([example, est])
        e = np.array(errs)
        psd_rows.append(dict(train_samples=n_tr, train_ms=n_tr / FS * 1e3,
                             bias_noise_db=float(e[:, clean_bins].mean()), std_noise_db=float(e[:, clean_bins].std()),
                             bias_wifi_db=float(e[:, wifi_core].mean()), std_wifi_db=float(e[:, wifi_core].std()),
                             p_no_frame=float(np.mean(e[:, wifi_core].mean(axis=1) < -10)),
                             bias_edge_db=float(e[:, near_edge & inband].mean()),
                             rms_inband_db=float(np.sqrt(np.mean(e[:, inband] ** 2)))))
        if n_tr == DET.train_len:
            err_main = e

    # --- detection with ideal / Welch / no whitening --------------------------------------------
    # One continuous capture: a noise-only training segment (train_len samples, no burst) right
    # before the detection window. Wi-Fi is the same on/off process across both, so the
    # estimate follows the interference that is actually present around the burst.
    #   ideal : true PSD of the detection window (noise + Wi-Fi x its frame occupancy)
    #   welch : Welch estimate from the preceding noise-only segment
    #   none  : flat PSD at the segment's total power (plain matched filter + local normalization)
    def stats3(sig):
        n_tr = DET.train_len
        wi, _, m = wifi_window(rng, site, n_tr + mf.L, return_mask=True)
        x = cnoise(rng, n_tr + mf.L, nmw) + wi
        xt, xd = x[:n_tr], x[n_tr:] + sig
        f, p = welch_psd(xt, DET.welch_seg)
        est = psd_on_grid(f, p, mf.f)
        ideal = true_psd(mf.f, nmw, site, occupancy=m[n_tr:].mean())
        flat = np.full(len(mf.f), pwr(xt))
        return mf(xd, ideal).max(), mf(xd, est).max(), mf(xd, flat).max()

    approaches = ("ideal", "welch", "none")
    null = np.array([stats3(0.0) for _ in range(RUN.pick(*MC.n_white_null))])
    thr = {a: float(np.quantile(null[:, i], 1 - DET.pfa[0], method="higher")) for i, a in enumerate(approaches)}
    snrs = np.arange(-32.0, -9.9, 2.0)
    pd_rows = []
    for snr in snrs:
        hits = np.zeros(3)
        n_sig = RUN.pick(*MC.n_white_sig)
        for _ in range(n_sig):
            a0 = int(rng.integers(16, DET.W - 16))
            s = WFM.window(rng, a0, mf.L) * np.sqrt(db2lin(snr) * nmw) * np.exp(2j * np.pi * rng.random())
            v = stats3(s)
            hits += np.array([v[i] > thr[a] for i, a in enumerate(approaches)])
        for i, a in enumerate(approaches):
            lo_, hi_ = wilson(hits[i], n_sig)
            pd_rows.append(dict(approach=a, snr_db=float(snr), pd=hits[i] / n_sig, ci_lo=lo_, ci_hi=hi_))
    snr50, snr90, pd_top = {}, {}, {}
    for a in approaches:
        c = np.array([r["pd"] for r in pd_rows if r["approach"] == a])
        cm = np.maximum.accumulate(c)                     # monotone envelope for interpolation
        snr50[a] = float(np.interp(0.5, cm, snrs)) if cm[-1] >= 0.5 and cm[0] <= 0.5 else np.nan
        snr90[a] = float(np.interp(0.9, cm, snrs)) if cm[-1] >= 0.9 and cm[0] <= 0.9 else np.nan
        pd_top[a] = float(c[-2:].mean())
    return dict(f=mf.f, true=tp, example=example, err=err_main, inband=inband, wifi_bins=wifi_bins, clean_bins=clean_bins,
                psd_rows=psd_rows, pd_rows=pd_rows, thr=thr, snr50=snr50, snr90=snr90, pd_top=pd_top,
                nmw=nmw, site=site, p_hit=float(np.mean([wifi_window(rng, site, DET.train_len + mf.L, True)[2][DET.train_len:DET.train_len + WFM.span + DET.W].any() for _ in range(400)])))


def exp_validation():
    """Section 6: fast statistic-level model vs full I/Q chain, for noise only, a weak drone and
    moderate Wi-Fi. One receiver, the same search (delay x CFO, x2 interpolation)."""
    rng = np.random.default_rng(RUN.seed + 3)
    nf = system_nf_db(HW, "bpf_first")
    nmw = noise_mw(nf)
    mf = MatchedFilter(W=DET.W, U=DET.U, cfo_bins=DET.cfo_bins)
    fc = FastCorr(DET.W, DET.U)
    site = study_site()
    fov = wifi_overlap(site["f_off"])
    inr = db2lin(site["p_dbm"]) / INTF.occupied_hz / (nmw / FS)
    snr_case = {False: -21.5, True: -19.5}   # drone SNR per case: near the steep part of each Pd curve
    n_full = RUN.pick(*MC.n_valid)
    n_tr = DET.train_len

    def full(snr, wifi):
        """Full I/Q: one capture = noise-only training segment + detection window, drone and
        Wi-Fi through the component chain; Welch PSD from the training segment after the chain."""
        sig = np.zeros(n_tr + mf.L, complex)
        if snr is not None:
            p_sig = db2lin(snr) * nmw
            rot = np.exp(2j * np.pi * rng.uniform(-PROP.cfo_max_hz, PROP.cfo_max_hz) * np.arange(mf.L) / FS)
            sig[n_tr:] = WFM.window(rng, int(rng.integers(16, DET.W - 16)), mf.L) * np.sqrt(p_sig) * rot \
                * np.exp(2j * np.pi * rng.random())
        intf, adj = wifi_window(rng, site, n_tr + mf.L) if wifi else (None, 0.0)
        r, _, _ = rx_chain(sig, rng, HW, intf=intf, adj_mw=adj)
        f, p = welch_psd(r[:n_tr], DET.welch_seg)
        return float(mf(r[n_tr:], psd_on_grid(f, p, mf.f)).max())

    def fast(snr, wifi, n):
        out = np.empty(n)
        for k in range(n):
            a, s = 1.0, 1.0
            if wifi:
                a, s = wifi_effect(fov, inr, *frame_occupancy(rng, site["duty"], T_TRAIN, T_SPAN))
            amp = 0.0 if snr is None else math.sqrt(WFM.E * db2lin(snr)) * a
            out[k] = fc.surfaces(rng, np.array([amp]), np.array([rng.uniform(16, DET.W - 16)]),
                                 rng.uniform(-PROP.cfo_max_hz, PROP.cfo_max_hz), np.array([s])).max()
        return out

    rows, dists = [], {}
    for wifi in (False, True):
        tag = "Wi-Fi" if wifi else "no Wi-Fi"
        f0 = fast(None, wifi, 4000)
        thr = float(np.quantile(f0, 1 - DET.pfa[0]))   # fast-model threshold, 1 % per window
        h0 = np.array([full(None, wifi) for _ in range(n_full)])
        snr_db = snr_case[wifi]
        h1 = np.array([full(snr_db, wifi) for _ in range(n_full // 2)])
        f1 = fast(snr_db, wifi, 2000)
        thr_full = float(np.quantile(h0, 1 - DET.pfa[0]))   # the full chain's own 1 % threshold
        k0, k1 = int((h0 > thr).sum()), int((h1 > thr_full).sum())
        pfa_ci, pd_ci = wilson(k0, len(h0)), wilson(k1, len(h1))
        ks = stats.ks_2samp(h0, f0)
        pd_fast = float((f1 > thr).mean())
        rows.append(dict(case=tag, threshold_fast=thr, threshold_full=thr_full, pfa_target=DET.pfa[0],
                         pfa_full=k0 / len(h0), pfa_full_lo=pfa_ci[0], pfa_full_hi=pfa_ci[1],
                         ks_h0=float(ks.statistic), snr_db=snr_db, pd_fast=pd_fast,
                         pd_full=k1 / len(h1), pd_full_lo=pd_ci[0], pd_full_hi=pd_ci[1],
                         pd_full_at_fast_thr=float((h1 > thr).mean()), n_full_h0=len(h0), n_full_h1=len(h1)))
        dists[tag] = (h0, f0, h1, f1, thr)
    # Significant discrepancy: Pd at matched false-alarm rate differs by more than 0.10, or the fast
    # model's threshold gives the full chain a false-alarm rate clearly above 2x the target
    for r in rows:
        r["flag"] = bool(abs(r["pd_full"] - r["pd_fast"]) > 0.10 or r["pfa_full_lo"] > 2 * r["pfa_target"])
    return dict(rows=rows, dists=dists)


def tail_threshold(x, pfa, tail=0.1):
    """Threshold for a false-alarm probability `pfa` from noise-only calibration statistics.
    Peaks-over-threshold: above the (1-tail) quantile u, exceedances are fitted with a
    generalized Pareto distribution, so P(T > g) = tail * GPD.sf(g - u). This extrapolates to
    1e-3 from a few thousand runs. The empirical quantile is used when there are enough
    exceedances (n*pfa >= 20) and as a fallback if the fit fails."""
    x = np.sort(np.asarray(x, float))
    if len(x) * pfa >= 20:
        return float(np.quantile(x, 1 - pfa, method="higher"))
    u = float(np.quantile(x, 1 - tail))
    y = x[x > u] - u
    try:
        c, _, sc = stats.genpareto.fit(y, floc=0.0)
        thr = u + float(stats.genpareto.isf(pfa / tail, c, 0.0, sc))
        if np.isfinite(thr) and thr > u:
            return thr
    except Exception:
        pass
    return float(np.quantile(x, 1 - pfa, method="higher"))


def exp_main_monte_carlo():
    """Section 7: Pd vs range for the five methods at Pfa 1e-2 and 1e-3."""
    rng = np.random.default_rng(RUN.seed + 4)
    net = Network4(with_wifi=True)
    keys = list(METHODS)
    n_cal, n_eval, n_tr = RUN.pick(*MC.n_cal), RUN.pick(*MC.n_eval), RUN.pick(*MC.n_trials)
    t0 = time.time()
    cal = {k: [] for k in keys}
    for i in range(n_cal):
        o = net.trial(rng)
        for k in keys:
            cal[k].append(o[k])
        if (i + 1) % max(1, n_cal // 4) == 0:
            print(f"    calibration {i+1}/{n_cal}  ({time.time()-t0:.0f} s)")
    thr = {(k, p): tail_threshold(cal[k], p) for k in keys for p in DET.pfa}
    ev = {k: [] for k in keys}
    for _ in range(n_eval):
        o = net.trial(rng)
        for k in keys:
            ev[k].append(o[k])
    held = {(k, p): (int(np.sum(np.array(ev[k]) > thr[(k, p)])), n_eval) for k in keys for p in DET.pfa}
    print(f"    thresholds set and checked  ({time.time()-t0:.0f} s)")

    ranges = np.array(MC.ranges_m, float)
    hits = {(k, p): np.zeros(len(ranges), int) for k in keys for p in DET.pfa}
    loc = [[] for _ in ranges]
    for ri, R in enumerate(ranges):
        for _ in range(n_tr):
            o = net.trial(rng, R)
            for k in keys:
                for p in DET.pfa:
                    hits[(k, p)][ri] += o[k] > thr[(k, p)]
            if o["E"] > thr[("E", DET.pfa[0])]:
                loc[ri].append(o["locE"])
        print(f"    R = {R:5.0f} m  " + "  ".join(f"{k}:{hits[(k, DET.pfa[0])][ri]/n_tr:.2f}" for k in keys)
              + f"   ({time.time()-t0:.0f} s)")
    # one illustrative trial for the CV-TBD figure, near the range where E is at 80 %
    pd_e = hits[("E", DET.pfa[0])] / n_tr
    R_ex = float(ranges[np.argmin(np.abs(pd_e - 0.8))])
    example = None
    for _ in range(40):
        o = net.trial(rng, R_ex, keep=True)
        if o["E"] > thr[("E", DET.pfa[0])] and o["locE"] < 150:
            example = (R_ex, o)
            break
    return dict(ranges=ranges, n=n_tr, hits=hits, thr=thr, held=held, loc=loc, example=example, grid=net.grid)


def detection_range(ranges, pd, level):
    """Distance where a (decreasing) Pd curve falls through `level`, linear interpolation."""
    pd = np.asarray(pd, float)
    if pd[0] < level:
        return np.nan
    below = np.where(pd < level)[0]
    if len(below) == 0:
        return np.nan
    i = below[0]
    return float(ranges[i - 1] + (level - pd[i - 1]) * (ranges[i] - ranges[i - 1]) / (pd[i] - pd[i - 1]))


def range_table(mc):
    """Detection range at Pd 50/80/90 % with a CI from the Wilson bounds of the Pd curve."""
    out = []
    for (k, p), h in mc["hits"].items():
        n = mc["n"]
        pd = h / n
        lo = np.array([wilson(x, n)[0] for x in h])
        hi = np.array([wilson(x, n)[1] for x in h])
        for lev in (0.5, 0.8, 0.9):
            out.append(dict(method=k, pfa=p, level=lev, range_m=detection_range(mc["ranges"], pd, lev),
                            range_lo=detection_range(mc["ranges"], lo, lev),
                            range_hi=detection_range(mc["ranges"], hi, lev)))
    return out


def rng_of(table, k, p, lev):
    for r in table:
        if r["method"] == k and r["pfa"] == p and r["level"] == lev:
            return r["range_m"]
    return np.nan


# ============================================================================
# FIGURES (one engineering conclusion per title)
# ============================================================================
FIG_NO = [0]


def set_style():
    from cycler import cycler
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": "#FDFEFE", "savefig.facecolor": BG,
        "axes.edgecolor": LGREY, "axes.grid": True, "grid.color": "#E3E8EF",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "font.size": 12, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": NAVY,
        "axes.titlelocation": "left", "axes.labelcolor": "#253246", "legend.frameon": False,
        "legend.fontsize": 10.5, "lines.linewidth": 2.2,
        "axes.prop_cycle": cycler(color=[BLUE, ORANGE, NAVY, GREY, DORANGE, LBLUE]),
    })


def new_fig(title, subtitle):
    from matplotlib.layout_engine import ConstrainedLayoutEngine
    fig = plt.figure(figsize=(13.33, 7.5))
    fig.set_layout_engine(ConstrainedLayoutEngine(rect=(0, 0.045, 1, 0.84), w_pad=0.1, h_pad=0.1))
    fig.text(0.012, 0.968, title, fontsize=19 if len(title) <= 74 else 16.5, weight="bold", color=NAVY, va="top")
    fig.text(0.012, 0.913, subtitle, fontsize=12.5, color=INK, va="top")
    return fig


def finish(fig, name, note="Simulated with the selected parts · synthetic DroneID-like waveform · hypothetical EIRP 0 dBm · not measured"):
    FIG_NO[0] += 1
    fig.text(0.012, 0.012, note, fontsize=9.5, color=GREY)
    fig.text(0.988, 0.012, f"Fig. {FIG_NO[0]}", fontsize=9.5, color=GREY, ha="right")
    show = matplotlib.get_backend().lower() not in _NON_INTERACTIVE
    if RUN.save_figures or not show:
        os.makedirs(RUN.outdir, exist_ok=True)
        path = os.path.join(RUN.outdir, f"fig{FIG_NO[0]:02d}_{name}.png")
        fig.savefig(path, dpi=150)
        if not show:
            print(f"    (display unavailable; saved {path})")
    plt.show() if show else plt.close(fig)


def fig1_chain(hw_res):
    nfa, nfb = hw_res["nf"]["bpf_first"], hw_res["nf"]["lna_first"]
    fig = new_fig(f"LNA first is {nfa - nfb:.2f} dB quieter: the filter loss counts in full when it comes first",
                  "Friis cascade with the selected parts: noise added by each stage (referred to the antenna) and running noise figure")
    ax1, ax2 = fig.subplots(1, 2, width_ratios=[1.1, 1])
    cols = {"BPF": LBLUE, "LNA": BLUE, "Attenuator": GREY, "SDR": ORANGE}
    names = {"bpf_first": "BPF first (selected)", "lna_first": "LNA first"}
    for x, o in enumerate(names):
        st, temps, cum = hw_res["stages"][o]
        bot = 0.0
        for (name, _, _), t in zip(st, temps):
            ax1.bar(x, t, 0.55, bottom=bot, color=cols[name], edgecolor="white", label=name if x == 0 else None)
            if t > 8:
                ax1.text(x, bot + t / 2, f"{name}\n{t:.0f} K", ha="center", va="center", fontsize=10.5,
                         color="white" if name in ("LNA", "SDR") else NAVY, weight="bold")
            bot += t
        ax1.text(x, bot + 6, f"NF {cum[-1]:.2f} dB", ha="center", weight="bold", color=NAVY, fontsize=13)
        ax2.plot(range(4), cum, "o-", color=BLUE if o == "bpf_first" else ORANGE, label=names[o])
        for i, (c, s) in enumerate(zip(cum, st)):
            ax2.annotate(f"{s[0]}\n{c:.2f}", (i, c), textcoords="offset points", ha="center", fontsize=9.5,
                         xytext=(0, 10 if o == "bpf_first" else -30), color=BLUE if o == "bpf_first" else DORANGE)
    ax1.set_xticks([0, 1], list(names.values()))
    ax1.set_ylabel("noise temperature added (K)")
    ax1.set_ylim(0, ax1.get_ylim()[1] * 1.12)
    ax1.legend(loc="upper right")
    ax1.set_title("Where the noise comes from")
    ax2.set_xticks(range(4), ["stage 1", "stage 2", "stage 3", "stage 4"])
    ax2.set_ylabel("noise figure after the stage (dB)")
    ax2.set_ylim(0, 3.2)
    ax2.legend(loc="lower right")
    ax2.set_title("Running noise figure")
    finish(fig, "chain_nf", note="Datasheet gains and losses; LNA NF back-solved to the 2.30 dB design value; SDR NF 8 dB assumed")


def fig2_blocker(hw_res):
    rows = hw_res["sweep"]
    cross = hw_res["cross_dbm"]
    title = (f"BPF first wins once an out-of-band blocker exceeds {cross:+.1f} dBm" if cross is not None
             else "LNA first stays quieter over the whole blocker range tested")
    fig = new_fig(title, "Out-of-band blocker 20 MHz away: SNR lost antenna → ADC, and power at the LNA output vs its OP1dB")
    ax1, ax2 = fig.subplots(1, 2)
    for o, col, lab in (("bpf_first", BLUE, "BPF first (selected)"), ("lna_first", ORANGE, "LNA first")):
        r = [x for x in rows if x["order"] == o]
        b = [x["blocker_dbm"] for x in r]
        ax1.plot(b, [x["snr_loss_db"] for x in r], "o-", color=col, label=lab)
        ax2.plot(b, [x["lna_out_dbm"] for x in r], "o-", color=col, label=lab)
    if cross is not None:
        ax1.axvline(cross, color=NAVY, ls=":")
    ax2.axhline(HW.lna_op1db_dbm, color=DORANGE, ls="--")
    ax2.text(-40, HW.lna_op1db_dbm + 1, f"LNA OP1dB +{HW.lna_op1db_dbm} dBm", color=DORANGE)
    ax1.set_xlabel("blocker at the antenna port (dBm)")
    ax1.set_ylabel("SNR lost antenna → ADC (dB)")
    ax1.set_title("Effective noise figure under a blocker")
    ax1.legend(loc="center left")
    ax2.set_xlabel("blocker at the antenna port (dBm)")
    ax2.set_ylabel("total LNA output power (dBm)")
    ax2.set_title(f"BPF first keeps the LNA {HW.bpf_rej_db + HW.bpf_il_db:.1f} dB further from compression")
    ax2.legend(loc="lower right")
    finish(fig, "blocker", note="Waveform-level chain: Rapp LNA at datasheet OP1dB, controller keeps the SDR 6 dB below its −15 dBm rating")


def fig3_waveform():
    rng = np.random.default_rng(RUN.seed + 5)
    b = WFM.burst(rng)
    fig = new_fig("A known sync symbol turns a burst 20 dB below the noise into a clear peak",
                  "Synthetic DroneID-like OFDM burst (assumption), its spectrum, and the matched-filter output in noise")
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
    ax = fig.add_subplot(gs[0, :])
    t = np.arange(len(b)) / FS * 1e6
    from scipy.ndimage import uniform_filter1d
    ax.plot(t, 10 * np.log10(uniform_filter1d(np.abs(b) ** 2, 16) + 1e-6), color=GREY, lw=1)
    for i in range(WFM.NSYM):
        s0, s1 = i * WFM.sym_len / FS * 1e6, (i + 1) * WFM.sym_len / FS * 1e6
        zc = i in WFM.ZC_SYMS
        ax.axvspan(s0, s1, color=ORANGE if zc else LBLUE, alpha=0.35 if zc else 0.15, lw=0)
        ax.text((s0 + s1) / 2, 6.5, f"sync {WFM.ZC_ROOTS[WFM.ZC_SYMS.index(i)]}" if zc else f"data {i+1}",
                ha="center", fontsize=10, color=DORANGE if zc else INK)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(-14, 9)
    ax.set_xlabel("time (µs)")
    ax.set_ylabel("power (dB)")
    ax.set_title(f"{WFM.NSYM} OFDM symbols, {len(b)/FS*1e6:.0f} µs; symbols 4 and 6 are Zadoff-Chu sync")
    ax2 = fig.add_subplot(gs[1, 0])
    psd = np.zeros(1024)
    for _ in range(30):
        x = WFM.burst(rng)
        seg = x[: (len(x) // 1024) * 1024].reshape(-1, 1024)
        psd += np.mean(np.abs(np.fft.fft(seg * np.hanning(1024), axis=1)) ** 2, axis=0)
    fax = np.fft.fftshift(np.fft.fftfreq(1024, 1 / FS)) / 1e6
    ax2.plot(fax, 10 * np.log10(np.fft.fftshift(psd) / psd.max()), color=BLUE)
    ax2.axvspan(-ZC_HALF_BW / 1e6, ZC_HALF_BW / 1e6, color=LBLUE, alpha=0.15, lw=0)
    ax2.set_xlim(-FS / 2e6, FS / 2e6)
    ax2.set_ylim(-45, 3)
    ax2.set_xlabel("frequency (MHz), capture band ±7.68 MHz")
    ax2.set_ylabel("PSD (dB)")
    ax2.set_title("9 MHz occupied inside the capture band")
    ax3 = fig.add_subplot(gs[1, 1])
    mf = MatchedFilter(W=DET.W, U=1, cfo_bins=(0.0,))
    nmw = noise_mw(system_nf_db(HW))
    snr = -20.0
    x = cnoise(rng, mf.L, nmw) + WFM.window(rng, 120, mf.L) * np.sqrt(db2lin(snr) * nmw)
    S = mf(x, np.full(len(mf.f), nmw))
    thr = float(stats.gamma.isf(1 - (1 - DET.pfa[0]) ** (1 / mf.n_cells), 2))
    ax3.plot(np.arange(DET.W), S, color=NAVY, lw=1.4)
    ax3.axhline(thr, color=ORANGE, ls="--")
    ax3.text(135, thr + 1, f"threshold {thr:.1f} (1 % false alarm over {DET.W} delays)", color=DORANGE, fontsize=10)
    ax3.set_xlabel("trial delay (samples)")
    ax3.set_ylabel("normalized statistic S")
    ax3.set_title(f"Matched-filter output at {snr:.0f} dB SNR: peak at the true delay")
    finish(fig, "waveform_mf")


def fig4_psd(ps):
    f = np.fft.fftshift(ps["f"]) * FS / 1e6
    tp = np.fft.fftshift(lin2db(ps["true"]))
    main = [r for r in ps["psd_rows"] if r["train_samples"] == DET.train_len][0]
    s50, s90, top = ps["snr50"], ps["snr90"], ps["pd_top"]
    if np.isnan(s90["none"]) and np.isfinite(s90["welch"]):
        title = (f"Whitening is what reaches 90 %: without it, bursts that meet a Wi-Fi frame are lost "
                 f"(Pd stops near {top['none']:.0%})")
    elif np.isfinite(s90["none"]) and np.isfinite(s90["welch"]):
        title = f"Whitening gains {s90['none'] - s90['welch']:.1f} dB at 90 % detection under intermittent Wi-Fi"
    else:
        title = "Whitening vs no whitening under intermittent Wi-Fi"
    fig = new_fig(title,
                  f"Study site: Wi-Fi {ps['site']['p_dbm']:.0f} dBm, {ps['site']['duty']:.0%} duty, over about half the burst band. "
                  f"Welch PSD from the {DET.train_len/FS*1e3:.2f} ms noise-only segment before each window")
    ax1, ax2, ax3 = fig.subplots(1, 3)
    for i, e in enumerate(ps["example"]):
        ax1.plot(f, np.fft.fftshift(lin2db(e)), color=LBLUE, lw=0.8, label="Welch estimates" if i == 0 else None)
    ax1.plot(f, tp, color=NAVY, lw=2.5, label="true, time-averaged")
    ax1.set_xlim(-FS / 2e6, FS / 2e6)
    ax1.set_xlabel("frequency (MHz)")
    ax1.set_ylabel("noise + interference PSD (dBm per sample)")
    ax1.set_title("True vs estimated PSD")
    ax1.legend(loc="upper left")
    err = np.fft.fftshift(ps["err"], axes=1)
    m, sd = err.mean(axis=0), err.std(axis=0)
    inb = np.fft.fftshift(ps["inband"])
    ax2.fill_between(f[inb], (m - sd)[inb], (m + sd)[inb], color=LBLUE, alpha=0.6, lw=0, label="±1 std")
    ax2.plot(f[inb], m[inb], color=NAVY, label="mean error")
    ax2.axhline(0, color=GREY, lw=1)
    ax2.set_xlabel("frequency (MHz), filter band")
    ax2.set_ylabel("estimated − true (dB)")
    ax2.set_title(f"Error (1σ): noise {main['std_noise_db']:.1f} dB, Wi-Fi bins {main['std_wifi_db']:.1f} dB")
    ax2.legend(loc="lower left")
    sty = {"ideal": (NAVY, "o-", "ideal PSD (known)"), "welch": (BLUE, "s-", "Welch-estimated PSD"),
           "none": (ORANGE, "^--", "no whitening")}
    for a, (c, st, lab) in sty.items():
        r = [x for x in ps["pd_rows"] if x["approach"] == a]
        snr = [x["snr_db"] for x in r]
        pd = np.array([x["pd"] for x in r])
        ax3.errorbar(snr, pd, yerr=err_bars(pd, [x["ci_lo"] for x in r], [x["ci_hi"] for x in r]),
                     fmt=st, color=c, capsize=2.5,
                     label=f"{lab}: 90 % at {s90[a]:.1f} dB" if np.isfinite(s90[a]) else f"{lab}: never 90 %")
    ax3.set_xlabel("drone SNR per sample (dB, vs receiver noise)")
    ax3.set_ylabel("probability of detection, one burst")
    ax3.set_title(f"One burst, {DET.pfa[0]:.0%} false alarm")
    ax3.axhline(0.9, color=LGREY, ls=":", lw=1)
    ax3.legend(loc="lower right", fontsize=9.5)
    finish(fig, "psd_whitening", note="Thermal kTB + cascaded NF (2.30 dB) + intermittent Wi-Fi; drone power is not part of the true PSD · 95 % CIs")


def fig5_thresholds(mc, val):
    s_ = np.linspace(-36, -14, 400)
    ncell_ = DET.W * len(DET.cfo_bins)

    def snr_at(K, p, lev=0.5):
        thr_ = stats.gamma.isf(1 - (1 - p) ** (1 / ncell_), 2 * K)
        pd_ = stats.ncx2.sf(2 * thr_, 4 * K, 4 * WFM.E * db2lin(s_) * K)
        return float(np.interp(lev, pd_, s_))

    g_acc = snr_at(1, DET.pfa[0]) - snr_at(DET.K, DET.pfa[0])
    held_ok = all(wilson(*mc["held"][(k, p)])[0] <= 2 * p for k in METHODS for p in DET.pfa)
    fig = new_fig(("Thresholds hold their false-alarm rate" if held_ok else "Some thresholds miss their false-alarm target (see summary)")
                  + f"; ideal aligned accumulation is worth {g_acc:.1f} dB",
                  "Analytic detection curves, held-out false-alarm check of every method, and the fast model against the full I/Q chain")
    ax1, ax2, ax3 = fig.subplots(1, 3)
    s = np.linspace(-36, -14, 200)
    ncell = DET.W * len(DET.cfo_bins)
    for K, col in ((1, GREY), (DET.K, NAVY)):
        for p, ls in zip(DET.pfa, ("-", "--")):
            thr = stats.gamma.isf(1 - (1 - p) ** (1 / ncell), 2 * K)
            pd = stats.ncx2.sf(2 * thr, 4 * K, 4 * WFM.E * db2lin(s) * K)
            ax1.plot(s, pd, ls, color=col, label=f"{K} burst{'s' if K > 1 else ''}, Pfa {p:g}")
    ax1.set_xlabel("pre-correlation SNR per burst (dB)")
    ax1.set_ylabel("probability of detection")
    ax1.set_title("Analytic: aligned accumulation, known track")
    ax1.legend(loc="lower right", fontsize=9.5)
    keys = list(METHODS)
    x = np.arange(len(keys))
    for j, (p, col) in enumerate(zip(DET.pfa, (BLUE, ORANGE))):
        vals, lo, hi = [], [], []
        for k in keys:
            h, n = mc["held"][(k, p)]
            ci = wilson(h, n)
            vals.append(h / n)
            lo.append(h / n - ci[0])
            hi.append(ci[1] - h / n)
        ax2.errorbar(x + (j - 0.5) * 0.28, vals, yerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)], fmt="o", color=col, capsize=4, label=f"target {p:g}")
        ax2.axhline(p, color=col, ls=":", lw=1.2)
    ax2.set_ylim(0, max(0.03, ax2.get_ylim()[1]))
    ax2.set_xticks(x, keys)
    ax2.set_xlabel("method")
    ax2.set_ylabel("false-alarm rate on held-out noise-only runs")
    ax2.set_title("Calibration check (tail-fitted thresholds)")
    ax2.legend(loc="upper right")
    labels, full, fast, lo, hi = [], [], [], [], []
    for r in val["rows"]:
        labels.append(f"Pd, {r['case']}\n{r['snr_db']:g} dB")
        full.append(r["pd_full"]); fast.append(r["pd_fast"]); lo.append(r["pd_full"] - r["pd_full_lo"]); hi.append(r["pd_full_hi"] - r["pd_full"])
    xx = np.arange(len(labels))
    ax3.bar(xx - 0.18, fast, 0.34, color=LBLUE, label="fast model")
    ax3.bar(xx + 0.18, full, 0.34, color=NAVY, yerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)], capsize=3, label="full I/Q chain")
    for x_, r in zip(xx, val["rows"]):
        ax3.text(x_, 0.03, f"full-chain Pfa at the\nfast threshold: {r['pfa_full']:.3f}", ha="center", va="bottom",
                 fontsize=9, color="white", weight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", fc=NAVY, ec="none"))
    ax3.set_xticks(xx, labels, fontsize=10)
    ax3.set_ylabel("probability of detection, one burst")
    ax3.set_ylim(0, 1.05)
    flags = [r for r in val["rows"] if r["flag"]]
    ax3.set_title("Fast model vs full I/Q chain: " + (", ".join(f"{r['case']} differs" for r in flags) if flags else "agree"))
    ax3.legend(loc="upper right")
    finish(fig, "thresholds_validation", note="Validation: each model at its own 1 % per-burst threshold (matched false alarm); Wi-Fi case = study site, Welch PSD from the preceding segment · 95 % CIs")


def fig6_pd_range(mc, table):
    r = mc["ranges"]
    p0 = DET.pfa[0]
    gap = rng_of(table, "E", p0, 0.5) - rng_of(table, "D", p0, 0.5)
    word = "adds" if gap > 0 else "loses"
    fig = new_fig(f"Detection vs distance: CV-TBD {word} {abs(gap):.0f} m over plain four-receiver accumulation at 50 %",
                  f"Urban, 25 % NLOS, intermittent Wi-Fi per site. Same 8 s observations for every method · {mc['n']} trials per range")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, p in zip(axes, DET.pfa):
        for k, (lab, col, sty) in METHODS.items():
            h = mc["hits"][(k, p)]
            pd = h / mc["n"]
            ci = np.array([wilson(x, mc["n"]) for x in h])
            ax.errorbar(r, pd, yerr=err_bars(pd, ci[:, 0], ci[:, 1]), fmt=sty, color=col, capsize=2.5, label=lab)
        for lev in (0.5, 0.8, 0.9):
            ax.axhline(lev, color=LGREY, lw=1, ls=":")
        ax.set_title(f"False-alarm probability {p:g} per 8 s")
        ax.set_xlabel("drone distance (m)")
    axes[0].set_ylabel("probability of detection within 8 s")
    axes[1].legend(loc="upper right")
    finish(fig, "pd_vs_range")


def fig7_increments(table):
    keys = list(METHODS)
    p0 = DET.pfa[0]
    pairs = [("A", "B", "accumulation"), ("A", "C", "receiver diversity"), ("B", "D", "4-rx accumulation"),
             ("D", "E", "grid + CV-TBD")]
    inc = {nm: rng_of(table, b, p0, 0.5) - rng_of(table, a, p0, 0.5) for a, b, nm in pairs}
    best = max(inc, key=lambda z: inc[z] if np.isfinite(inc[z]) else -1e9)
    fig = new_fig(f"Largest single step: {best} (+{inc[best]:.0f} m at 50 %, Pfa {p0:g})",
                  "Detection range at Pd 50 / 80 / 90 % for each method (bars: 95 % CI from the Pd confidence bounds), and the step each addition makes")
    axes = fig.subplots(1, 3, width_ratios=[1, 1, 0.9])
    for ax, p in zip(axes[:2], DET.pfa):
        w = 0.26
        for j, (lev, col) in enumerate(zip((0.5, 0.8, 0.9), (NAVY, BLUE, LBLUE))):
            vals = np.array([rng_of(table, k, p, lev) for k in keys])
            lo = np.array([[r["range_lo"] for r in table if r["method"] == k and r["pfa"] == p and r["level"] == lev][0] for k in keys])
            hi = np.array([[r["range_hi"] for r in table if r["method"] == k and r["pfa"] == p and r["level"] == lev][0] for k in keys])
            yerr = err_bars(vals, lo, hi)
            ax.bar(np.arange(5) + (j - 1) * w, np.nan_to_num(vals), w * 0.95, color=col, yerr=yerr, capsize=2,
                   label=f"Pd {lev:.0%}")
        ax.set_xticks(range(5), keys)
        ax.set_ylabel("detection range (m)")
        ax.set_title(f"Pfa {p:g} per 8 s")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
        ax.legend(loc="upper center", fontsize=9.5, ncol=3)
        ax.grid(axis="x", visible=False)
    ax = axes[2]
    y = np.arange(len(pairs))
    for j, (p, col) in enumerate(zip(DET.pfa, (NAVY, ORANGE))):
        vals = [rng_of(table, b, p, 0.5) - rng_of(table, a, p, 0.5) for a, b, _ in pairs]
        ax.barh(y + (j - 0.5) * 0.36, np.nan_to_num(vals), 0.34, color=col, label=f"Pfa {p:g}")
        for yy, v in zip(y + (j - 0.5) * 0.36, vals):
            if np.isfinite(v):
                ax.text(v + (8 if v >= 0 else -8), yy, f"{v:+.0f} m", va="center", ha="left" if v >= 0 else "right", fontsize=10)
    ax.axvline(0, color=NAVY, lw=1)
    ax.set_yticks(y, [f"{a}→{b}\n{nm}" for a, b, nm in pairs])
    ax.invert_yaxis()
    ax.set_xlabel("range gained at Pd 50 % (m)")
    ax.set_title("Incremental contributions")
    ax.legend(loc="center right", fontsize=9.5)
    ax.set_xlim(min(0, ax.get_xlim()[0]) - 60, ax.get_xlim()[1] + 180)
    finish(fig, "range_increments", note=f"Missing bars: the level is never reached (or always exceeded) inside the simulated {MC.ranges_m[0]}–{MC.ranges_m[-1]} m span")


def fig8_tbd(mc):
    if mc["example"] is None:
        print("    (no illustrative CV-TBD example found; figure skipped)")
        return
    R, o = mc["example"]
    g = mc["grid"]
    ext = [g.ys[0], g.ys[-1], g.xs[0], g.xs[-1]]
    fig = new_fig("CV-TBD: evidence from eight bursts adds up along one straight, constant-velocity path",
                  f"Drone starting near {R:.0f} m. Single-burst spatial evidence, accumulated CV-TBD map, and the recovered path vs truth")
    axes = fig.subplots(1, 3)
    for ax, M, ttl in ((axes[0], o["maps"][0], "One burst: TDOA grid evidence L₁(p)"),
                       (axes[1], o["acc"], "CV-TBD accumulated over 8 bursts")):
        im = ax.imshow(M, origin="lower", extent=ext, aspect="auto", cmap="Blues")
        ax.plot(o["track"][:, 1], o["track"][:, 0], color=ORANGE, lw=3, label="true path")
        ax.set_title(ttl)
        ax.set_xlabel("cross-range (m)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.85)
        ax.legend(loc="upper right", fontsize=9.5)
    axes[0].set_ylabel("range (m)")
    ax = axes[2]
    tr, pa = o["track"], o["path"]
    ax.plot(tr[:, 1], tr[:, 0], "o-", color=ORANGE, lw=3, label="true CV path")
    ax.plot(pa[:, 1], pa[:, 0], "s--", color=NAVY, lw=2, label="recovered CV path")
    ax.plot(*NET.rx_xy[:, ::-1].T, "^", color=GREY, ms=9, label="receivers")
    cx, cy = tr[:, 1].mean(), tr[:, 0].mean()
    span = max(300, np.ptp(np.r_[tr[:, 0], pa[:, 0]]) * 1.6, np.ptp(np.r_[tr[:, 1], pa[:, 1]]) * 1.6)
    ax.set_xlim(cx - span / 2, cx + span / 2)
    ax.set_ylim(cy - span / 2, cy + span / 2)
    ax.set_aspect("equal")
    ax.set_xlabel("cross-range (m)")
    ax.set_title(f"End-position error {o['locE']:.0f} m (50 m cells)")
    ax.legend(loc="upper right", fontsize=9.5)
    finish(fig, "cv_tbd_example")


def fig9_localization(mc):
    r = mc["ranges"]
    med = [np.median(x) if len(x) >= 5 else np.nan for x in mc["loc"]]
    p80 = [np.quantile(x, 0.8) if len(x) >= 5 else np.nan for x in mc["loc"]]
    i = int(np.nanargmin(np.abs(r - 1500)))
    fig = new_fig(f"Localization is a by-product: median end-position error {med[i]:.0f} m at {r[i]:.0f} m",
                  f"Method E, detections at Pfa {DET.pfa[0]:g}: error of the CV-TBD end position (secondary metric, reported separately)")
    ax = fig.add_subplot(111)
    ax.plot(r, med, "o-", color=NAVY, label="median")
    ax.plot(r, p80, "s--", color=BLUE, label="80th percentile")
    ax.set_xlabel("drone distance (m)")
    ax.set_ylabel("end-position error (m)")
    ax.legend(loc="upper left")
    finish(fig, "localization", note="Error grows with range: 800 m baseline gives poor range resolution along the bearing, and weak detections lock onto noise · fewer than 5 detections omitted")


# ============================================================================
# CSV + ENGINEERING SUMMARY
# ============================================================================
def write_csv(name, rows):
    if not RUN.save_csv or not rows:
        return
    os.makedirs(RUN.outdir, exist_ok=True)
    with open(os.path.join(RUN.outdir, name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def summary(hw, ps, val, mc, table):
    p1, p2 = DET.pfa
    L = []
    add = L.append
    add("=" * 96)
    add("ENGINEERING SUMMARY  (simulation, mode = %s, seed = %d)" % (RUN.mode, RUN.seed))
    add("=" * 96)
    add("Datasheet values : antenna 5 dBi; BPF 0.7 dB IL / 29.5 dB rejection; LNA 21 dB gain, OP1dB +20.7 dBm;")
    add("                   attenuator 1.6 dB min, 0-31.5 dB; SDR -15 dBm max input, 12-bit ADC.")
    add("Assumptions      : synthetic DroneID-like waveform; HYPOTHETICAL EIRP 0 dBm; LNA NF 1.4 dB (back-solved);")
    add("                   SDR NF 8 dB; path-loss exponent 2.8; 25 % NLOS (+12 dB, +20-80 m); 10 ns timing error;")
    add("                   Wi-Fi -65 dBm median (sigma 6 dB), 15-35 % duty; CV motion 3-16 m/s; 1 s burst spacing.")
    add(f"Simulated        : system NF {hw['nf']['bpf_first']:.2f} dB (BPF first) / {hw['nf']['lna_first']:.2f} dB (LNA first); "
        f"BPF first better above a {hw['cross_dbm']} dBm out-of-band blocker.")
    m = [r for r in ps["psd_rows"] if r["train_samples"] == DET.train_len][0]
    add("")
    add("Q1  Noise / interference PSD estimation accuracy")
    for r in ps["psd_rows"]:
        add(f"    {r['train_ms']:5.2f} ms training: noise bins bias {r['bias_noise_db']:+.2f} dB, std {r['std_noise_db']:.2f} dB; "
            f"Wi-Fi bins bias {r['bias_wifi_db']:+.2f} dB, std {r['std_wifi_db']:.2f} dB; in-band RMS {r['rms_inband_db']:.2f} dB")
    add(f"    Receiver-noise bins are estimated to a fraction of a dB. Wi-Fi bins carry the error: a short window")
    add(f"    sees a random share of the frames (duty {ps['site']['duty']:.0%}; with 0.27 ms training "
        f"{ps['psd_rows'][0]['p_no_frame']:.0%} of windows see no frame at all), so the")
    add(f"    estimate tracks the CURRENT interference rather than the long-run average. That is what the detector")
    add(f"    needs; the long-run average is only reached after several ms.")
    s, s9, top = ps["snr50"], ps["snr90"], ps["pd_top"]
    add("")
    add("Q2  Whitening benefit (single burst, 1 % false alarm, study site with Wi-Fi over half the burst band)")
    for a, nm in (("ideal", "ideal PSD "), ("welch", "Welch PSD "), ("none", "no whitening")):
        add(f"    {nm}: SNR for 50 % {s[a]:6.1f} dB, for 90 % " + (f"{s9[a]:6.1f} dB" if np.isfinite(s9[a]) else "  never")
            + f", Pd at the top of the SNR range {top[a]:.2f}")
    add(f"    About {ps['p_hit']:.0%} of bursts overlap a Wi-Fi frame. Without whitening those bursts are lost whatever the")
    add(f"    SNR, so Pd stops near {top['none']:.0%}. Whitening keeps them (the Wi-Fi half of the band is discarded,")
    add(f"    the clean half still detects). At 50 % the approaches are within the Monte Carlo noise; the gain shows at")
    dw = s9["welch"] - s9["ideal"]
    add(f"    high Pd. Estimated (Welch) vs ideal PSD: " + (f"{dw:+.1f} dB at 90 %"
        + (" (within the Monte Carlo noise)." if abs(dw) < 0.6 else ".") if np.isfinite(dw) else "n/a."))

    def inc(a, b, p, lev):
        return rng_of(table, b, p, lev) - rng_of(table, a, p, lev)

    def line(a, b, nm):
        parts = []
        for p in (p1, p2):
            for lev in (0.5, 0.8, 0.9):
                v = inc(a, b, p, lev)
                base = rng_of(table, a, p, lev)
                db = 10 * PROP.pl_exponent * np.log10((base + v) / base) if np.isfinite(v) else np.nan
                parts.append(f"{lev:.0%}@{p:g}: {v:+.0f} m (~{db:+.1f} dB)" if np.isfinite(v) else f"{lev:.0%}@{p:g}: n/a")
        add(f"    {a}->{b} {nm}: " + "; ".join(parts))

    add("")
    add("Detection range (m) at Pd 50/80/90 %, [95 % CI from Pd bounds]")
    for p in (p1, p2):
        add(f"  Pfa {p:g}:")
        for k in METHODS:
            cells = []
            for lev in (0.5, 0.8, 0.9):
                r = [x for x in table if x["method"] == k and x["pfa"] == p and x["level"] == lev][0]
                cells.append(f"{r['range_m']:6.0f} [{r['range_lo']:.0f}-{r['range_hi']:.0f}]" if np.isfinite(r["range_m"]) else "   n/a")
            add(f"    {METHODS[k][0]:<42}" + "  ".join(cells))
    held = ", ".join(f"{k} {mc['held'][(k, p1)][0]}/{mc['held'][(k, p1)][1]}" for k in METHODS)
    held2 = ", ".join(f"{k} {mc['held'][(k, p2)][0]}/{mc['held'][(k, p2)][1]}" for k in METHODS)
    add(f"  Held-out false alarms: Pfa {p1:g} -> {held};  Pfa {p2:g} -> {held2}")
    add("")
    add("    (dB = equivalent link-budget change through the path-loss exponent: 10 n log10(R2/R1))")
    add("Q3  Accumulating 8 bursts instead of single bursts")
    line("A", "B", "")
    add("    Far below the 6.4 dB of ideal aligned accumulation (Fig. 5): burst timing is unknown, so each burst")
    add("    contributes its own strongest peak, noise peaks included; at the SNRs that set the range those noise")
    add("    maxima are a large part of the sum.")
    add("Q4  Adding three receivers")
    line("A", "C", "(independent OR)")
    line("B", "D", "(accumulated)")
    add("    The other three receivers are 250-650 m further from a drone on this side of the network, so their")
    add("    bursts are 2-6 dB weaker, and the OR over 4x more cells needs a higher threshold. Diversity mainly")
    add("    raises the high-Pd ranges (NLOS fades on one link are covered by another).")
    add("Q5  CV-TBD beyond four-receiver accumulation")
    line("D", "E", "")
    de = [inc("D", "E", p, 0.5) for p in (p1, p2)]
    ok = [np.isfinite(x) for x in de]
    if all(ok) and min(de) > 25:
        add("    E beats D at both false-alarm levels. D adds each receiver's strongest peak wherever it is, so it")
        add("    accumulates 32 noise maxima; E only adds peaks whose relative delays match one position (TDOA) and")
        add("    positions that line up on a straight constant-velocity path, which removes most of that noise")
        add("    and outweighs the extra hypotheses (cells x velocities) it searches.")
    elif all(ok) and max(de) <= 25:
        add("    E does not beat D here. Its grid and CV path search test many more hypotheses, which raises its")
        add("    threshold, and NLOS excess delay and timing error spread its evidence across cells. Spatial")
        add("    consistency then buys a position estimate, not range.")
    elif all(ok):
        add(f"    Mixed: E vs D is {de[0]:+.0f} m at Pfa {p1:g} and {de[1]:+.0f} m at {p2:g}. The stricter the false-alarm")
        add("    requirement, the more E's larger hypothesis search (cells x velocities) costs in threshold, which")
        add("    eats the gain from its spatial consistency. Check with accurate mode before relying on it.")
    add("Q6  Sensitivity to the false-alarm requirement (50 % range, Pfa 1e-2 -> 1e-3)")
    for k in METHODS:
        a, b = rng_of(table, k, p1, 0.5), rng_of(table, k, p2, 0.5)
        add(f"    {k}: {a:.0f} -> {b:.0f} m ({b - a:+.0f} m)" if np.isfinite(a) and np.isfinite(b) else f"    {k}: n/a")
    add("Q7  Why these are not validated real-world ranges")
    add("    - the waveform is a synthetic DroneID-like burst and the 0 dBm EIRP is hypothetical;")
    add("    - propagation is a 2-D log-distance model with random NLOS, no buildings, no antenna patterns;")
    add("    - Wi-Fi is a statistical model; real sites need measurement;")
    add("    - the network Monte Carlo uses the fast statistic-level model:")
    for r in val["rows"]:
        add(f"        {r['case']} (drone {r['snr_db']} dB): full chain at the fast model's 1 % threshold -> Pfa {r['pfa_full']:.3f} "
            f"[{r['pfa_full_lo']:.3f}-{r['pfa_full_hi']:.3f}]; Pd at matched 1 % false alarm: full {r['pd_full']:.2f} "
            f"[{r['pd_full_lo']:.2f}-{r['pd_full_hi']:.2f}] vs fast {r['pd_fast']:.2f}; KS distance of H0 statistics {r['ks_h0']:.2f}"
            + ("   <-- DISCREPANCY" if r["flag"] else ""))
    bad = [r for r in val["rows"] if r["flag"]]
    if bad:
        for r in bad:
            sign = "optimistic" if r["pd_fast"] > r["pd_full"] else "pessimistic"
            add(f"      {r['case']}: the fast model is {sign} by {abs(r['pd_fast'] - r['pd_full']):.2f} in Pd. It treats the local noise")
            add(f"      normalization and the Welch estimate as exact; in the full chain frames that start or stop inside")
            add(f"      the window and PSD-estimation noise cost more. Ranges under Wi-Fi in the main experiment are")
            add(f"      therefore {sign}; use them to compare methods (all share the bias), not as absolute ranges.")
    else:
        add("      No significant discrepancy at this sample size: the fast model is adequate for comparing methods.")
    add("    - nothing here is a measurement; field data on real Mini 2 bursts are required.")
    text = "\n".join(L)
    print(text)
    if RUN.save_csv:
        os.makedirs(RUN.outdir, exist_ok=True)
        with open(os.path.join(RUN.outdir, "summary.txt"), "w") as fh:
            fh.write(text + "\n")


# ============================================================================
def main():
    ap = argparse.ArgumentParser(description="Focused passive RF drone detection study")
    ap.add_argument("--accurate", action="store_true", help="high-accuracy mode (final results)")
    ap.add_argument("--quick", action="store_true", help="quick mode")
    ap.add_argument("--save", action="store_true", help="also save figures as PNG")
    ap.add_argument("--seed", type=int, default=None)
    args, _ = ap.parse_known_args()
    if args.accurate:
        RUN.mode = "accurate"
    if args.quick:
        RUN.mode = "quick"
    RUN.save_figures = RUN.save_figures or args.save
    if args.seed is not None:
        RUN.seed = args.seed
    set_style()
    t0 = time.time()

    def tick(msg):
        print(f"[{time.time()-t0:6.1f} s] {msg}")

    tick(f"mode = {RUN.mode}")
    tick("hardware: Friis cascade and blocker sweep")
    hw = exp_hardware()
    fig1_chain(hw)
    fig2_blocker(hw)
    fig3_waveform()
    tick("noise / interference PSD estimation and whitening")
    ps = exp_psd_and_whitening()
    tick("fast model vs full I/Q chain")
    val = exp_validation()
    tick("main Monte Carlo: five methods vs range")
    mc = exp_main_monte_carlo()
    table = range_table(mc)
    fig4_psd(ps)
    fig5_thresholds(mc, val)
    fig6_pd_range(mc, table)
    fig7_increments(table)
    fig8_tbd(mc)
    fig9_localization(mc)

    write_csv("nf_cascade.csv", [dict(order=o, nf_db=v) for o, v in hw["nf"].items()])
    write_csv("blocker_sweep.csv", hw["sweep"])
    write_csv("psd_estimation.csv", ps["psd_rows"])
    write_csv("whitening_pd_vs_snr.csv", ps["pd_rows"])
    write_csv("validation_fast_vs_full.csv", val["rows"])
    rows = []
    for (k, p), h in mc["hits"].items():
        for R, x in zip(mc["ranges"], h):
            lo, hi = wilson(x, mc["n"])
            rows.append(dict(method=k, pfa=p, range_m=R, pd=x / mc["n"], ci_lo=lo, ci_hi=hi, n=mc["n"],
                             threshold=mc["thr"][(k, p)]))
    write_csv("pd_vs_range.csv", rows)
    write_csv("detection_ranges.csv", table)
    write_csv("false_alarm_check.csv", [dict(method=k, pfa=p, false_alarms=h, n=n) for (k, p), (h, n) in mc["held"].items()])
    summary(hw, ps, val, mc, table)
    tick(f"done. Output folder: {os.path.abspath(RUN.outdir)}")


if __name__ == "__main__":
    main()
