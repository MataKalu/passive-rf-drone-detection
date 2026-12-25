# Passive RF Drone Detection

**Four passive receivers detect a drone 19% farther than one, by finding its radio bursts below the noise and tracking them before deciding.**

A Python simulation of a complete passive detection system: receiver hardware, OFDM signal, urban propagation, Wi-Fi interference, detection and tracking. It answers one question: which design choices increase detection range?

![Evidence building up over eight radio bursts](images/tracking.gif)

*Each burst adds evidence to a map of possible drone positions. This is a typical flight, 1.25 km from the network.*

## Results

![Detection probability against distance](images/detection_range.png)

| | One receiver | Four receivers + tracking | Gain |
|---|---|---|---|
| Range at 90% detection | 1,205 m | **1,430 m** | **+19%** |
| Range at 80% detection | 1,336 m | **1,504 m** | **+13%** |
| Range at 50% detection | 1,530 m | **1,665 m** | **+9%** |

Both designs have the same false-alarm limit, 1% per 8-second decision. The thresholds were checked on 2,000 separate noise-only runs.

## How it works

### 1. Receiver chain

The design uses real parts: antenna, band-pass filter (BPF), low-noise amplifier (LNA), attenuator and software-defined radio. The main decision was whether the filter or the amplifier comes first. For stages with noise factor $F_i$ and gain $G_i$:

$$F_{sys} = F_1 + \frac{F_2 - 1}{G_1} + \frac{F_3 - 1}{G_1 G_2} + \cdots$$

| Order | System noise figure | With a strong nearby transmitter |
|---|---|---|
| **BPF first (selected)** | 2.30 dB | LNA sees the blocker 30 dB weaker |
| LNA first | 1.64 dB | LNA reaches compression at about 0 dBm |

**Decision:** filter first. It costs 0.66 dB in a quiet band, but keeps the receiver linear near a cell tower.

![Receiver chain under a strong blocker](images/receiver_chain.png)

### 2. Signal and matched filter

The drone signal is a synthetic OFDM burst with two known Zadoff-Chu sync symbols. Correlating against 1,024 known samples gives about 30 dB of processing gain, so a burst 20 dB below the noise becomes a clear peak.

![OFDM burst, spectrum and matched-filter output](images/waveform_detector.png)

### 3. Whitening against Wi-Fi

The detector estimates the noise spectrum from the millisecond before each burst (Welch method) and uses it to suppress the frequencies occupied by Wi-Fi. This raises peak detection from about 80% to 97%.

![Detection with and without whitening](images/whitening.png)

### 4. Fusion and track-before-detect

For every candidate position $p$, the receivers' signals are aligned by their expected time differences of arrival (TDOA) and added to give the evidence $L_k(p)$ of burst $k$. The evidence is then accumulated along straight, constant-velocity paths:

$$V_k(p, v) = L_k(p) + V_{k-1}(p - v \Delta t, v)$$

A drone is declared only after all eight bursts, when the best path passes the threshold. Noise peaks rarely line up with one position and one path, so weak signals stand out. The winning path also gives the drone's position and velocity.

## Comparing five designs

![Five detection methods compared](images/all_methods.png)

| Method | 50% range | 80% range | 90% range |
|---|---|---|---|
| A. One receiver, strongest burst | 1,530 m | 1,336 m | 1,205 m |
| B. One receiver, eight bursts added | 1,581 m | 1,368 m | 1,264 m |
| C. Four receivers, any one detects | 1,533 m | 1,381 m | 1,298 m |
| D. Four receivers, all bursts added | 1,608 m | 1,446 m | 1,383 m |
| **E. TDOA fusion + track-before-detect** | **1,665 m** | **1,504 m** | **1,430 m** |

Method E has the longest range at every detection level, and also at a ten times stricter false-alarm limit. Simply adding receivers helps less, because the extra ones are farther from the drone.

## Simulated environment

| Parameter | Value |
|---|---|
| Receivers | 4, up to 800 m apart |
| Observation | 8 s, one burst per second |
| Drone | Constant velocity, 3 to 16 m/s |
| Propagation | Urban path loss (exponent 2.8), 25% NLOS links with extra loss and delay |
| Interference | Intermittent Wi-Fi, different at each receiver |
| Receiver timing error | 10 ns |

A fast statistical model runs the thousands of network trials. It was checked against the full I/Q signal chain and agreed within the statistical uncertainty.

## Run it

```
pip install -r requirements.txt
python drone_detection_study.py --quick --save
python drone_detection_study.py --accurate --save
```

Quick mode gives a first look. Accurate mode reproduces the results above in a few minutes. Figures and data are saved to `study_output`.

## Files

| File | Purpose |
|---|---|
| `drone_detection_study.py` | The complete simulation |
| `results/` | Data from the accurate run, with a full written summary |
| `images/` | Figures on this page |

## Scope

This is a simulation. The waveform is synthetic and the drone's transmit power (0 dBm) is assumed, so the results compare designs rather than predict real-world range.

## Author

Mata Kaluski
