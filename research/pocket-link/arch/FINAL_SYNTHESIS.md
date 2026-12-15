# FINAL SYNTHESIS — HX-241 PERFORMANCE TARGETS: HONEST ACHIEVABLE ENVELOPE

## Summary of findings

Every hypothesis tested against the HX-241 targets (direct ≥1,000 km/hop, ~500 Mbps, <20 ms one-way latency, multi-hop) using only internal smartphone hardware has been **falsified or rejected**. The three targets are **mutually incompatible** with internal smartphone hardware under established physics (Friis path loss, Shannon-Hartley capacity, thermal noise kTB, speed of light, water EM skin depth, 1/d³ near-field decay).

This is a rigorous computational finding, not an excuse. All models, parameters, seeds, and outputs are preserved under `research/pocket-link/models/python/` and committed to git.

## Hypothesis classification summary

| ID | Mechanism | Classification | Key result |
|---|---|---|---|
| HYP-01 | Magnetic NFMI OOK (LRA→magnetometer) | Supported (cm range only) | BER=0 at 1–5 cm; max reliable range ~6 cm |
| HYP-02 | AM/ASK magnetic at LRA resonance | Rejected | Carrier aliasing on 100–400 Hz ODR magnetometers |
| HYP-03 | Capacitive body coupling | Inconclusive (nominal OK, worst-case fails) | 62 mV nominal; 5.14 µV worst-case (fails 1 mV threshold) |
| HYP-04 | Galvanic body coupling | Rejected | 0.5 mA safety limit forces undetectable signal |
| HYP-05 | Hybrid magnetic + capacitive | Supported as synthesis | Composes HYP-01 + HYP-03; cm-to-meter scale |
| HYP-06 | Far-field EM at 1,000 km/500 Mbps | **Rejected (falsified)** | Best throughput at 1,000 km: 10 Mbps (2% of target); required TX power 590 W–3.8 GW |
| HYP-07 | Near-field magnetic at 1,000 km | **Rejected (falsified)** | 1/d³ decay; below magnetometer noise by 427 dB at 1,000 km |
| HYP-08 | Water-based (EM/acoustic/seismic) | **Rejected (falsified)** | Sea water opaque; acoustic 152 kbps at 1,000 km + 11-min latency + prohibited transducers |
| HYP-09 | Multi-hop store-and-forward | **Rejected** | Per-hop reliability 3.7×10⁻⁶ → e2e ≈0; throughput bottlenecked at 0.05 Mbps |
| HYP-10 | Unconventional (gravitational/neutrino/quantum) | **Rejected** | Requires km-scale/accelerator hardware; no-FTL theorem |
| HYP-11 | Resonant inductive coupling (car-key/PKE analogy) | Supported, short-range only | Max range 7.65 cm phone-phone; ~1 m car-scale; Q-boost cannot overcome 1/d³ |
| HYP-12 | Water conduction/EM at 50–100 km | Rejected for bare hardware | m² electrodes + ground return needed; EM needs km-scale antenna |
| HYP-13 | Water deep-dive (EM/acoustic/seismic/body) | **Rejected (falsified)** | All water types: 0 Mbps at 1,000 km; no continuous water column between pocketed phones; body tissue opaque |
| HYP-14 | Car-key/PKE field-interaction analogy | Verified physics, cm-to-meter | 125 kHz LF; wavelength 2.4 km; coupling 1/d³; max phone-phone 7.65 cm |
| HYP-15 | Trilemma (all three targets simultaneously) | **Rejected (falsified)** | Required TX power 590 W–3.8 GW vs 0.2 W phone max; required BW ~10 THz vs 20 MHz |

## Achievable envelope (computed, not assumed)

### A. Maximum range for 500 Mbps (best case across frequency/bandwidth/power)
| Configuration | Max range for 500 Mbps |
|---|---|
| 450 MHz, 100 MHz BW, 10 W | 47.6 km |
| 900 MHz, 100 MHz BW, 10 W | 23.8 km |
| 450 MHz, 20 MHz BW, 0.2 W (smartphone-realistic) | **<1 km** (capacity at 1 m = 37 Mbps, falls below 500 Mbps immediately) |

**Best case: 47.6 km — 21× short of the 1,000 km requirement.** At smartphone-realistic power (0.2 W) and bandwidth (20 MHz), 500 Mbps is not achievable at ANY range (even at 1 m separation, capacity is 37 Mbps and falls below 500 Mbps within meters).

### B. Maximum throughput at 1,000 km
| Configuration | Throughput at 1,000 km | vs 500 Mbps target |
|---|---|---|
| 450 MHz, 1 GHz BW, 10 W | 10.1 Mbps | 2.0% |
| 900 MHz, 100 MHz BW, 10 W | 2.5 Mbps | 0.5% |
| 900 MHz, 20 MHz BW, 0.2 W (smartphone-realistic) | **0.05 Mbps** | **0.01%** |

**Best case: 10.1 Mbps — requires 1 GHz bandwidth and 10 W, neither available on a smartphone.** At smartphone-realistic settings: 0.05 Mbps (99.99% below target).

### C. What would be required for 500 Mbps at 1,000 km
| Frequency | Bandwidth | Required TX power |
|---|---|---|
| 450 MHz | 20 MHz | 956 MW (119.8 dBm) |
| 450 MHz | 100 MHz | 4.4 kW (66.5 dBm) |
| 450 MHz | 1 GHz | 590 W (57.7 dBm) |
| 900 MHz | 20 MHz | 3.8 GW (125.8 dBm) |

**Required TX power: 590 W–3.8 GW.** Smartphone max is ~0.2 W (23 dBm). **Gap: 3,000×–19,000,000× beyond phone capability.** Required bandwidth for 500 Mbps at 1 W tx: 1,000 GHz (beyond usable spectrum).

### D. Latency
- Propagation delay at 1,000 km: 3.3 ms one-way (within 20/50 ms budget — **latency is NOT the binding constraint**).
- Multi-hop: latency accumulates; 10 hops = 101 ms one-way (exceeds 50 ms max).
- Sound (acoustic) at 1,000 km: 667 seconds (11 minutes) — vastly over budget.

### E. Multi-hop (1,000 km hops)
- Per-hop reliability at smartphone power: 3.7×10⁻⁶ (~100% packet loss)
- End-to-end reliability at ≥2 hops: ≈ 0
- Throughput bottlenecked at 0.05 Mbps per hop
- **Multi-hop cannot amplify per-hop capacity; it compounds failure.**

## The trilemma

The three targets cannot be satisfied simultaneously with internal smartphone hardware:

| Target pair | Achievable | Sacrifice required for third |
|---|---|---|
| 1,000 km + <20 ms | YES (propagation delay 3.3 ms) | Throughput collapses to 0.05 Mbps |
| 500 Mbps + <20 ms | YES at ≤47.6 km (best case) | Range collapses to <47.6 km |
| 1,000 km + 500 Mbps | NO at any latency | Requires 590 W–3.8 GW tx power |

**All three simultaneously: impossible with internal smartphone hardware.**

## What IS achievable (honest, short-range only)

The only mechanisms that work at all are **centimeter-to-meter scale**:
- HYP-01 magnetic NFMI: BER=0 at 1–5 cm, max ~6 cm (simulation)
- HYP-03 capacitive body: 62 mV nominal (body water as conductor), but worst-case fails
- HYP-05 hybrid: cm-to-meter selection diversity

These are **pocket-proximity** technologies (1–10 cm), suitable for device pairing / touch-based exchange — **not** a 1,000 km network medium.

## What would be required to meet the targets (honest gap analysis)

To achieve 1,000 km / 500 Mbps / <20 ms, one or more of the following is required — **none available on a smartphone**:
- TX power: 590 W–3.8 GW (phone: 0.2 W) — **3,000×–19,000,000× gap**
- Bandwidth: 1 GHz (phone: ~20 MHz cellular) — **50× gap**
- Antenna: km-scale phased array or ELF waveguide (phone: internal ~10 cm, 0 dBi)
- Continuous water column between phones (does not exist for pocketed phones)
- Acoustic transducers (prohibited)
- Particle accelerator + multi-ton detector (neutrino — prohibited physics)

## Conclusion

**The HX-241 performance targets (1,000 km direct hop, ~500 Mbps, <20 ms) are not achievable with internal smartphone hardware under established physics.** This is not an implementation limitation — it is a fundamental physics limit (Friis + Shannon + kTB + speed of light + water skin depth).

**Recommendation:** The target architecture should be re-scoped:
- Short-range (1–10 cm) pocket-proximity communication via magnetic NFMI (HYP-01) and/or capacitive body coupling (HYP-03) — physically viable, simulation-supported, requires physical validation.
- Long-range networking must use infrastructure (cell towers, satellites,
  fiber) — which violates the "no relay / no existing network" constraint, or
  the range/throughput targets must be reduced by orders of magnitude.

## Key files

- `models/python/hx241_500mbps_farfield.py` + `_run1.json` — Far-field EM Friis/Shannon at targets
- `models/python/hx241_500mbps_nearfield.py` + `_run1.json` — Near-field magnetic 1/d³ + car-key/PKE analogy
- `models/python/hx241_500mbps_water.py` + `_run1.json` — Water EM/acoustic/seismic deep-dive
- `models/python/hx241_500mbps_carkey_pke.py` + `_run1.json` — Car-key/PKE 125 kHz LF inductive coupling
- `models/python/hx241_500mbps_multihop.py` + `_run1.json` — Multi-hop reliability/throughput/latency vs hops
- `models/python/hx241_500mbps_trilemma.py` + `_run1.json` — Trilemma + achievable envelope
- `docs/HYPOTHESIS_13_water_deep.md` — Water hypothesis doc
- `docs/HYPOTHESIS_14_car_key_pke.md` — Car-key/PKE hypothesis doc
- `docs/HYPOTHESIS_15_trilemma.md` — Trilemma hypothesis doc
- `docs/HYPOTHESIS_06_*` through `HYPOTHESIS_12_*` — Prior hypothesis docs (10 Mbps target)

All hypotheses, models, code, parameters, seeds, outputs, and falsifications are preserved in `research/pocket-link/` on branch `mission/smartphone-pocket-link`, committed and pushed to `https://github.com/saranmatsa/xpock.git`.
