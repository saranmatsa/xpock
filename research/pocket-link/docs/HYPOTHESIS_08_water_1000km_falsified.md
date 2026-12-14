# HYPOTHESIS HYP-08 — WATER-BASED COMMUNICATION AT 1,000 KM / 500 MBPS: FALSIFIED

## 1. Falsifiable hypothesis
**HYP-08:** Water — as signal carrier (acoustic pressure wave), propagation medium (EM through water), or coupling mechanism (body water / ions) — can enable a direct ≥1,000 km link between two pocketed smartphones at ≥500 Mbps with <20 ms latency.

**Null hypothesis H0-08:** Water's EM conductivity causes extreme skin-depth attenuation; underwater acoustic requires prohibited transducers and has kHz-scale bandwidth and minute-scale latency at 1,000 km; body water only couples over centimeters-to-meters (HYP-03/HYP-04). None reaches 1,000 km / 500 Mbps.

**Falsification condition:** If all three water sub-mechanisms (W1 EM-through-water, W2 underwater acoustic, W3 smartphone seismic/body-mechanical) fail to reach 500 Mbps at 1,000 km AND/OR require prohibited hardware, HYP-08 is rejected.

## 2. Sub-mechanisms investigated

| Sub-mechanism | Water's role | Hardware needed | Prior art cited |
|---|---|---|---|
| W1 | EM propagation medium (fresh/sea/pure water) | None beyond internal conductors (optimistic) | ITU-R P.527, UT Austin EM, Glasgow RF-in-water |
| W2 | Signal carrier (acoustic pressure wave) | Acoustic speaker + microphone — PROHIBITED | Thorp's formula, ACM TOSN 3546827, Nature Reviews EE |
| W3 | Coupling medium (body water/ions; saturated ground) | Vibrator + accelerometer (internal) | MyShake SciAdv 1501055, Sci. Rep. 2024 |

## 3. Mathematical model
`models/python/water_channel_model.py`
- W1: EM complex propagation constant, skin depth δ=1/α, power loss 8.686·2·α dB/m, capacity = B log2(1+SNR)
- W2: Thorp absorption + geometric spreading (TL = k·10log(d) + d·a(f)), capacity = B log2(1+SNR)
- W3: Seismic spreading + intrinsic absorption (Q=50), MEMS accelerometer noise

Water parameters (documented, not tuned):
- Fresh water: σ=0.01 S/m, εᵣ=80
- Sea water: σ=5 S/m, εᵣ=80 (ITU-R P.527 world average)
- Pure water: σ=1e-6 S/m, εᵣ=80 (idealized lower bound, NOT realistic between pocketed phones)

## 4. Executed results (seed/sweep documented in water_run1.json)

### W1: EM through water, tx=23 dBm (0.2 W), BW=20 MHz
| Water | Distance | Freq | Skin depth | Total att | RX power | SNR | Capacity | vs 500 Mbps |
|---|---|---|---|---|---|---|---|---|
| Pure | 1 km | 100 Hz | 62 km | 3.3 dB | +19.7 dBm | 120.7 dB | 802 Mbps | 160% |
| Pure | 10 km | 100 Hz | 62 km | 5.8 dB | +17.2 dBm | 118.2 dB | 785 Mbps | 157% |
| Pure | 100 km | 100 Hz | 62 km | 30.8 dB | -7.8 dBm | 93.2 dB | 619 Mbps | 124% |
| Pure | 100 km | 1 kHz | 48 km | 39.4 dB | -16.4 dBm | 84.6 dB | 562 Mbps | 112% |
| Fresh | 1 km | 100 Hz | 503 m | 37.5 dB | -14.5 dBm | 86.5 dB | 574 Mbps | 115% |
| Fresh | 1 km | 1 kHz | 159 m | 112.1 dB | -89.1 dBm | 11.8 dB | 80 Mbps | 16% |
| Sea | ALL distances/freqs | — | — | — | — | — | NOT detectable | 0% |

**Critical constraint: two pocketed phones are NOT immersed in a continuous water column.** There is no water path between them — only air, bodies, clothing. Water exists only within each body (~60% water), already modeled as HYP-03 (capacitive body, cm-to-meter range). So W1's "pure water at 100 km" result is physically irrelevant to the pocketed-phone scenario. Fresh water works only at ~1 km; sea water is completely opaque to EM at all tested frequencies/distances.

### W2: Underwater acoustic, source level 170 dB re 1 uPa (optimistic), BW=10 kHz
| Distance | Freq | Absorption dB/km | Total att | RX level | SNR | Capacity | Latency (1500 m/s) |
|---|---|---|---|---|---|---|---|
| 1 km | 100 Hz | ~0 | 0 dB | 170 dB | 110 dB | 365 kbps | 667 ms |
| 10 km | 100 Hz | ~0 | 20 dB | 150 dB | 90 dB | 299 kbps | 6.7 s |
| 100 km | 100 Hz | ~0 | 40 dB | 130 dB | 70 dB | 231 kbps | 66.7 s |
| 1,000 km | 100 Hz | ~0 | 64 dB | 106 dB | 45.8 dB | **152 kbps** | **667 s (11 min)** |

At 1,000 km: capacity = 152 kbps = **0.03% of 500 Mbps target**; latency = 667 seconds = **13,000× over the 50 ms max**.
**Hardware prohibition:** underwater acoustic requires acoustic transducers (speaker + microphone), which are explicitly PROHIBITED ("No cameras, flashlights, screens, speakers, microphones").

### W3: Smartphone seismic (vibrator → ground → accelerometer)
| Distance | Freq | Total att | RX power | SNR | Capacity | Detectable? |
|---|---|---|---|---|---|---|
| 1 km | 1 Hz | 60.6 dB | -60.6 dBm | 93.4 dB | 3.1 kbps | YES |
| 1 km | 10 Hz | 65.5 dB | -65.5 dBm | 88.5 dB | 2.9 kbps | YES |
| 10 km | 1 Hz | 85.5 dB | -85.5 dBm | 68.5 dB | 2.3 kbps | YES |
| 10 km | 10 Hz | 134.6 dB | -134.6 dBm | 19.4 dB | 0.65 kbps | marginal |
| 100 km | ALL | — | — | — | — | NOT detectable |
| 1,000 km | ALL | — | — | — | — | NOT detectable |

**Critical constraint:** phone in a pocket has poor mechanical coupling to ground (MyShake: phones bolted to shake tables record well; free/sliding phones clip amplitudes). Not detectable beyond ~10-20 km.

## 5. Classification: REJECTED (falsified)

HYP-08 is **rejected** for the 1,000 km / 500 Mbps target:
- W1 EM-through-water: pure water (unrealistic) reaches ~500 Mbps only at ≤100 km; fresh water at ~1 km; sea water completely blocked. **No continuous water path exists between pocketed phones anyway.**
- W2 underwater acoustic: 152 kbps at 1,000 km (0.03% of target), 667 s latency (13,000× over budget), AND requires prohibited acoustic transducers.
- W3 smartphone seismic: not detectable beyond ~20 km, kbps rates, poor pocket coupling.

## 6. Boundary / sensitivity / failure cases tested
- Water conductivity 1e-6 → 5 S/m: 6 orders of magnitude, sea water blocks all EM
- Frequency 100 Hz → 100 MHz: higher f = higher attenuation in water
- Distance 1 km → 1,000 km: exponential EM attenuation in conductive water; linear+absorption in acoustic
- Source level 170 dB (optimistic large transducer): still only 152 kbps at 1,000 km acoustic
- Pocket coupling (seismic): poor, not modeled as a gain — real-world worse

## 7. Honest trade-off statement
Water does not solve the range/throughput/latency trilemma:
- EM through pure water: ~500 Mbps at ≤100 km (unrealistic medium for pocketed phones)
- EM through fresh water: ~500 Mbps at ~1 km
- Underwater acoustic: reaches 1,000 km but at 152 kbps with 11-minute latency, and needs prohibited hardware
- Body water (capacitive/galvanic): cm-to-meter range only (HYP-03/HYP-04)

None of the water mechanisms approaches 1,000 km / 500 Mbps / <20 ms simultaneously.
