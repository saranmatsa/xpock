# HYPOTHESIS HYP-15 — HX-241 TRILEMMA: 1,000 KM + 500 MBPS + <20 MS MUTUALLY INCOMPATIBLE WITH INTERNAL SMARTPHONE HARDWARE

## 1. Falsifiable hypothesis

**HYP-15:** Some combination of internal smartphone hardware (CPU, GPU,
transistors, memory, built-in magnetometer, LRA haptic actuator, internal
conductors) and physical mechanism (far-field EM, near-field magnetic,
water-based EM/acoustic/seismic, body conduction, car-key/PKE inductive,
multi-hop store-and-forward) can satisfy ALL THREE HX-241 targets
simultaneously:

1. Direct range per hop ≥ 1,000 km (actual link, not network-assisted)
2. Throughput ~500 Mbps sustained usable application data
3. One-way latency < 20 ms (50 ms max)

**Null hypothesis H0-15:** The three targets are mutually incompatible with
internal smartphone hardware under established physics (Friis path loss,
Shannon-Hartley capacity, thermal noise kTB, speed of light, Earth
curvature, water skin depth, 1/d^3 near-field decay). Latency (3.3 ms
one-way at 1,000 km) is achievable; capacity is not.

**Falsification condition:** If the maximum Shannon capacity at 1,000 km
across all physically permissible (frequency, bandwidth, transmit power,
antenna gain) combinations is below 500 Mbps, AND required TX power /
bandwidth for 500 Mbps at 1,000 km exceeds smartphone limits by orders of
magnitude, AND multi-hop compounds rather than solves the deficit, HYP-15 is
rejected.

## 2. Physical mechanism and assumptions

The only regime capable of reaching km scale at all is far-field EM
radiation. All other regimes (near-field magnetic 1/d^3, water EM skin
depth, acoustic Thorp attenuation, seismic, body conduction) are bounded to
centimeter-to-kilometer scales at kbps rates — documented in HYP-01/06/07/08/
13/14 and prior work.

Far-field EM mechanism (Friis + Shannon):
- Prx = Ptx * Gtx * Grx * (lambda / (4 * pi * d))^2
- C = B log2(1 + SNR), SNR = Prx / (k T B)
- Required TX power for 500 Mbps: solve SNR = 2^(500e6/B) − 1, then
  Prx_dbm = N + SNR_db, Ptx_dbm = Prx_dbm − Grx + FSPL
- Required bandwidth at fixed power: bisection on B
- Max range at fixed power/BW: bisection on distance where C = 500e6

Assumptions (legitimate, documented, not tuned):
- A1. TX power: 0.2 W (23 dBm, typical smartphone cellular max) and 1 W
  (30 dBm, absolute max, rarely sustained); swept to 10 W as optimistic
  upper bound.
- A2. Antenna gain 0 dBi (omnidirectional; no phased array fits inside a
  pocket).
- A3. Antenna characteristic size 0.1 m (10 cm internal).
- A4. Receiver sensitivity −100 dBm (typical radio).
- A5. Thermal noise kTB at 290 K.
- A6. Frequency swept 100 MHz – 24 GHz; bandwidth 1 MHz – 10 GHz.
- A7. Free-space path loss (optimistic — ignores foliage, body absorption,
  multipath, Earth curvature blockage).
- A8. Latency = propagation delay d/c (optimistic lower bound; ignores
  processing, queuing, retransmission).
- A9. Line-of-sight required; Earth curvature limits horizon at phone height
  ~1.5 m to ~8.7 km (two-horizon sum). At 1,000 km Earth blocks LOS entirely.

## 3. Supporting and contradicting evidence (cited)

Contradicting (established physics):
- Free-space path loss grows as d^2 * f^2 (Friis transmission equation). At
  1,000 km, FSPL = 145–168 dB across 450–5800 MHz.
- Shannon-Hartley theorem: C = B log2(1+SNR); capacity bounded by bandwidth
  and SNR.
- Thermal noise floor kTB: −114 dBm at 1 MHz, −104 dBm at 10 MHz,
  −84 dBm at 1 GHz.
- Electrically small antennas: radiation efficiency << 1 for d << lambda.
- Earth horizon: d ~ sqrt(2 R h); phone at 1.5 m → horizon ~8.7 km.

## 4. Mathematical model

`models/python/hx241_500mbps_trilemma.py` — analyses A–H:
- A. required_tx_power_for_capacity (Friis + Shannon inverse)
- B. required_bandwidth_for_capacity (bisection on B at fixed power)
- C. max_range_for_capacity (bisection on distance)
- D. shannon_capacity_bps across configs at 1,000 km
- E. propagation_delay_ms vs latency budget
- F. earth_horizon_km
- G. trilemma table (achievable target-pairs)
- H. honest gap (required vs available)

## 5. Implementation and executed results

`models/python/hx241_500mbps_trilemma.py` executed; output in
`hx241_500mbps_trilemma_run1.json`.

### A. Required TX power for 500 Mbps at 1,000 km

| Frequency | Bandwidth | Required TX power | vs phone max (0.2 W) | Feasible on phone? |
|---|---|---|---|---|
| 450 MHz | 20 MHz | 956 MW (119.8 dBm) | 4.8 billion× | NO |
| 450 MHz | 1 GHz | **590 W (57.7 dBm)** | **2,950×** | NO |
| 900 MHz | 20 MHz | 3.82 GW (125.8 dBm) | 19.1 billion× | NO |
| 900 MHz | 1 GHz | 2.36 kW (63.7 dBm) | 11,800× | NO |

Best case across the sweep: 590 W at 450 MHz / 1 GHz BW — still 2,950×
beyond phone max of 0.2 W.

### B. Required bandwidth for 500 Mbps at 1,000 km at 1 W tx

| Frequency | Required bandwidth | vs cellular 20 MHz |
|---|---|---|
| 450 MHz | 10 THz | 500,000× |
| 900 MHz | 10 THz | 500,000× |
| 1.8 GHz | 10 THz | 500,000× |
| 2.4 GHz | 10 THz | 500,000× |

Required bandwidth ~10 THz (bisection hit the 10 THz search ceiling — i.e.
even 10 THz at 1 W does not close the link; true requirement is higher or
infeasible).

### C. Max range for 500 Mbps at smartphone power (0.2 W, 20 MHz)

| Frequency | Max range | vs 1,000 km | Achieves 1,000 km? |
|---|---|---|---|
| 450 MHz | 14.5 km | 69× short | NO |
| 900 MHz | 7.2 km | 138× short | NO |
| 1.8 GHz | 3.6 km | 277× short | NO |
| 2.4 GHz | 2.7 km | 369× short | NO |

At smartphone-realistic power (0.2 W) and bandwidth (20 MHz), 500 Mbps is
not achievable at ANY range — even at 1 m separation capacity is ~614 Mbps
but falls below 500 Mbps within meters (~7–14 km max depending on frequency).

### D. Max throughput at 1,000 km

Best case in sweep: 450 MHz / 1 GHz BW / 10 W → ~10 Mbps (2% of target).
Smartphone-realistic (900 MHz / 20 MHz / 0.2 W): **0.05 Mbps** (0.01% of
target).

### E + F. Latency and Earth horizon

| Quantity | Value | vs budget |
|---|---|---|
| Propagation delay 1,000 km one-way | 3.336 ms | ✓ within 20/50 ms |
| RTT 1,000 km | 6.671 ms | ✓ within budget |
| Earth horizon (phone 1.5 m) | 8.74 km | ✗ blocks LOS at 1,000 km |

**Latency is NOT the binding constraint.** 3.3 ms one-way is well within the
20 ms goal / 50 ms max. Capacity is the binding constraint. Earth curvature
blocks direct line of sight at 1,000 km — no relay/satellite allowed.

## 6. Boundary / sensitivity / failure cases tested

- TX power 0.001 W → 100 W: capacity scales linearly in power (low-SNR
  regime), never reaches 500 Mbps at 1,000 km.
- Bandwidth 1 MHz → 10 GHz: helps but FSPL grows with f^2; still fails.
- Frequency 100 MHz → 24 GHz: higher f = higher FSPL, worse.
- All configurations: meets_capacity = False, all_targets_met = False.
- Multi-hop (separate model hx241_500mbps_multihop): per-hop capacity at
  1,000 km = 0.05 Mbps (smartphone-realistic); end-to-end throughput =
  bottleneck hop (no amplification); reliability = (p_success)^N collapses;
  latency grows linearly; 10 hops → 101 ms one-way (exceeds 50 ms max).

## 7. Classification: REJECTED (falsified)

HYP-15 is **rejected**. All three HX-241 targets simultaneously are **not
achievable** with internal smartphone hardware under established physics:

- Required TX power: 590 W – 3.8 GW vs phone max 0.2 W (gap 3,000× –
  19,000,000×).
- Required bandwidth: ~10 THz vs ~20 MHz cellular (gap 500,000×).
- Antenna: km-scale phased array or ELF waveguide needed vs 10 cm internal.
- Earth curvature: blocks LOS at 1,000 km (horizon 8.7 km at phone height).
- Multi-hop: compounds failure, does not amplify capacity.

This is not an engineering optimization problem — it is a fundamental
physics limit (Friis + Shannon + kTB + speed of light + Earth curvature).

## 8. Honest trade-off statement (the trilemma)

| Target pair | Achievable? | Sacrifice required for third |
|---|---|---|
| 1,000 km + <20 ms latency | YES (propagation delay 3.3 ms) | Throughput collapses to 0.05 Mbps |
| 500 Mbps + <20 ms | YES at short range (≤7–14 km) | Range collapses to <14 km |
| 1,000 km + 500 Mbps | NO at any latency | Requires 590 W – 3.8 GW TX power |
| **All three** | **NO** | — |

## 9. What IS achievable (honest envelope)

The only mechanism that produces a reproducible link with internal smartphone
hardware is **magnetic near-field (NFMI, LRA coil → 3-axis magnetometer)**:

- Range: 5–10 cm (pocket-proximity), max ~0.5 m with aggressive coil
- Throughput: ~150 kbps theoretical max (magnetometer ODR-limited)
- Latency: <1 ms single hop
- Reliability: BER=0 at short range with FEC

This is a **device-pairing / touch-exchange medium**, not a 1,000 km network.

## 10. What would be required (violates constraints)

To achieve 1,000 km / 500 Mbps / <20 ms, one or more of:
- TX power: 590 W – 3.8 GW (phone: 0.2 W)
- Bandwidth: ~10 THz (phone: ~20 MHz cellular)
- Antenna: km-scale phased array (phone: 10 cm internal, 0 dBi)
- Continuous water column between phones (does not exist)
- Acoustic transducers (prohibited)
- Relay/satellite infrastructure (prohibited — server may assist computation
  but never relay)

None are available on an ordinary smartphone.

## 11. Reproducibility

- Model: `models/python/hx241_500mbps_trilemma.py`
- Executed output: `models/python/hx241_500mbps_trilemma_run1.json` (exit 0)
- Companion models: hx241_500mbps_farfield.py, hx241_500mbps_nearfield.py,
  hx241_500mbps_water.py, hx241_500mbps_carkey_pke.py,
  hx241_500mbps_multihop.py
- Constants: c = 299,792,458 m/s; k = 1.380649e-23 J/K; T = 290 K;
  Earth radius = 6,371,000 m
- Deterministic physical models; no Monte Carlo; no seeds required

## Git state

Committed and pushed to `mission/smartphone-pocket-link` on
`https://github.com/saranmatsa/xpock.git` alongside
`models/python/hx241_500mbps_trilemma.py` and its run output.
