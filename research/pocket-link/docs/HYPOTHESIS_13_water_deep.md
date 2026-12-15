# HYPOTHESIS HYP-13 — WATER-BASED COMMUNICATION AT 1,000 KM / 500 MBPS / 20 MS: DEEP-DIVE

## 1. Falsifiable hypothesis

**HYP-13:** Water — as signal carrier (acoustic pressure wave), propagation
medium (EM through water), or coupling mechanism (body water/ions) — can
enable a direct ≥1,000 km link between two pocketed smartphones at ≥500 Mbps
with <20 ms one-way latency (50 ms max).

**Null hypothesis H0-13:** Water's EM conductivity causes extreme skin-depth
attenuation; there is no continuous water column between pocketed phones
(only air, bodies, clothing); underwater acoustic requires prohibited
transducers (speaker/microphone) and has minute-scale latency at 1,000 km;
body water only couples over centimeters-to-meters. None reaches
1,000 km / 500 Mbps / <20 ms.

**Falsification condition:** If all three water sub-mechanisms (W1 EM
through water, W2 underwater acoustic, W3 smartphone seismic/body-mechanical)
fail to reach 500 Mbps at 1,000 km AND/OR require prohibited hardware,
HYP-13 is rejected.

## 2. Physical mechanism and assumptions

### W1 — EM through water (water as propagation medium / EM-field modifier)
Mechanism: time-varying currents radiate EM waves that propagate through a
conductive dielectric (water). Complex propagation constant
gamma = alpha + j beta; attenuation constant alpha from
sigma/(omega*epsilon) loss tangent; skin depth delta = 1/alpha; power loss
8.686*2*alpha dB/m. Capacity = B log2(1+SNR).

Assumptions (legitimate, documented, not tuned):
- A1. Water types: fresh (sigma 0.01 S/m), sea (sigma 5 S/m, ITU-R P.527),
  pure/deionized (sigma 1e-6 S/m, idealized lower bound), body tissue
  (sigma ~0.28 S/m at 10–100 kHz, epsilon_r ~80, Gabriel et al.). All
  epsilon_r = 80, mu_r = 1.
- A2. TX power 23 dBm (0.2 W, smartphone cellular max); BW 20 MHz.
- A3. Plane-wave propagation (no spreading term — optimistic).
- A4. Air-water interface loss 6 dB (optimistic; real reflection is larger).
- A5. Thermal noise kTB at 290 K.

### W2 — Underwater acoustic (water as signal carrier / pressure wave)
Mechanism: acoustic pressure wave; Thorp's absorption + geometric spreading
(TL = k*10*log10(d) + d*a(f)); capacity = B log2(1+SNR); latency = d /
1500 m/s.

Assumptions:
- B1. Source level 170 dB re 1 uPa (optimistic, large transducer).
- B2. Spherical spreading k=2; Thorp absorption valid ~100 Hz–3 kHz.
- B3. Approximate ambient noise 60–80 dB re 1 uPa.
- B4. Requires acoustic transducer (speaker + microphone) — PROHIBITED by
  mission constraints ("No cameras, flashlights, screens, speakers,
  microphones").

### W3 — Smartphone seismic / mechanical (water-saturated ground as coupling medium)
Mechanism: vibrator -> ground -> accelerometer; spherical spreading +
intrinsic absorption exp(-pi f t/Q), Q=50, shear speed 1000 m/s.

Assumptions:
- C1. TX power 0 dBm (vibrator, optimistic).
- C2. Phone mechanically coupled to ground — NOT true for a phone in a
  pocket (MyShake: phones bolted to shake tables record well; free/sliding
  phones clip amplitudes). Poor coupling not modeled as a penalty -> real
  world worse.
- C3. Thermal noise placeholder.

## 3. Supporting and contradicting evidence (cited)

Contradicting (established physics):
- EM attenuation in water / skin depth: UT Austin EM lectures; ITU-R P.527;
  IMEKO TC4 2020; University of Glasgow RF-in-water. Sea water sigma ~5 S/m
  is ~500x fresh water.
- Underwater acoustic attenuation: Thorp's formula; Francois-Garrison;
  ACM TOSN 3546827; Nature Reviews EE underwater acoustic review. Speed of
  sound in water 1500 m/s.
- Smartphone seismic: MyShake (Science Advances 1501055); Scientific Reports
  smartphone seismic/structural monitoring (2024). Pocket coupling poor.
- Body conductivity ~0.28 S/m at 10–100 kHz: Gabriel et al.;
  niremf.ifac.cnr.it.

## 4. Mathematical model

`models/python/hx241_500mbps_water.py`
- W1: em_attenuation_np_per_m, em_skin_depth_m, em_power_loss_db_per_m,
  em_wavelength_m; evaluate_em_water (attenuation + interface loss + Friis-free
  plane-wassume + Shannon).
- W2: thorp_absorption_db_per_km, acoustic_transmission_loss_db,
  evaluate_acoustic_water.
- W3: seismic_ground_attenuation_db (spreading + absorption), evaluate_seismic.
- body_water_dielectric_loading: wavelength in body tissue vs antenna size;
  antenna/lambda ratio.

## 5. Implementation and executed results

`models/python/hx241_500mbps_water.py` executed; output in
`hx241_500mbps_water_run1.json`. Sweep: distance {1, 10, 100, 1000 km} x
frequency {100 Hz, 1 kHz, 10 kHz, 100 kHz, 1 MHz, 100 MHz} x water type
{pure, fresh, sea, body}; acoustic {1, 10, 1000 km} x {100 Hz, 1 kHz, 10 kHz};
seismic {1, 10, 1000 km} x {1, 10, 100 Hz}.

### W1: EM through water at 1,000 km (tx = 23 dBm, BW = 20 MHz)

| Water | Freq | Skin depth | Total att | RX power | SNR | Capacity | vs 500 Mbps |
|---|---|---|---|---|---|---|---|
| Pure | 100 Hz | 62 km | 284 dB | −261 dBm | −160 dB | 0 Mbps | 0% |
| Pure | 1 MHz | 47 km | 372 dB | −349 dBm | −248 dB | 0 Mbps | 0% |
| Fresh | 100 Hz | 503 m | 34,522 dB | −34,499 dBm | −34,398 dB | 0 Mbps | 0% |
| Fresh | 1 kHz | 159 m | 109,133 dB | −109,110 dBm | −109,009 dB | 0 Mbps | 0% |
| Sea | 100 Hz | 22.5 m | 771,824 dB | −771,801 dBm | −771,700 dB | 0 Mbps | 0% |
| Sea | 100 MHz | 2.35 cm | 738,263,533 dB | −738,263,511 dBm | −738,263,410 dB | 0 Mbps | 0% |
| Body | 100 Hz | 95 m | 182,651 dB | −182,628 dBm | −182,527 dB | 0 Mbps | 0% |
| Body | 1 MHz | 959 mm | 18,120,000 dB | −18,119,946 dBm | −18,119,844 dB | 0 Mbps | 0% |

**Critical constraint: two pocketed phones are NOT immersed in a continuous
water column.** There is no water path between them — only air, bodies,
clothing. Water exists only within each body (~60% water). So W1's "pure
water at 100 km" results are physically irrelevant to the pocketed-phone
scenario. Fresh water fails at ~1 km; sea water is completely opaque to EM
at all tested frequencies/distances; body tissue is opaque.

Body-tissue dielectric loading (water as EM-field modifier): at 100 kHz,
wavelength in body = 18.9 m (antenna/lambda = 0.005, electrically
infinitesimal); at 10 MHz, lambda = 1.75 m (antenna/lambda = 0.057); at 100
MHz, lambda = 32 cm (antenna/lambda = 0.31); at 1 GHz, lambda = 33.5 mm
(antenna/lambda = 3.0 but attenuation 102 dB/m). A phone-scale 10 cm
antenna is electrically infinitesimal wherever the body is remotely
transparent, and severely lossy at higher frequencies. Radiation resistance
~0 → cannot radiate detectable power through/into body tissue.

### W2: Underwater acoustic at 1,000 km (source level 170 dB, BW 10 kHz)

| Freq | Absorption dB/km | Total att | RX level | SNR | Capacity | Latency (1500 m/s) |
|---|---|---|---|---|---|---|
| 100 Hz | ~0 | 64 dB | 106 dB | 45.8 dB | **152 kbps** | **666,667 ms (11.1 min)** |
| 1 kHz | ~0 | 129 dB | 41 dB | −19 dB | 180 bps | 11.1 min |
| 10 kHz | high | 1,247 dB | −1,077 dB | −1,137 dB | 0 bps | 11.1 min |

At 1,000 km: capacity = 152 kbps = **0.03% of 500 Mbps target**; latency =
666,667 ms = **13,300× over the 50 ms max**. Requires acoustic transducer
(speaker + microphone) — PROHIBITED.

### W3: Smartphone seismic at 1,000 km

| Freq | Total att | RX power | SNR | Capacity | Detectable |
|---|---|---|---|---|---|
| 1 Hz | 666 dB | −666 dBm | −512 dB | 0 bps | NO |
| 10 Hz | 5,578 dB | −5,578 dBm | −5,424 dB | 0 bps | NO |
| 100 Hz | 54,696 dB | −54,696 dBm | −54,542 dB | 0 bps | NO |

Not detectable beyond ~10–20 km (prior work). Poor pocket coupling makes
real-world worse.

## 6. Boundary / sensitivity / failure cases tested

- Water conductivity 1e-6 → 5 S/m (6 orders of magnitude): sea water blocks
  all EM; fresh water blocks beyond ~1 km; pure water (unrealistic medium)
  still only skin depth tens of km with electrically-infinitesimal antenna.
- Frequency 100 Hz → 100 MHz: higher f = higher attenuation in conductive
  water; antenna/lambda improves but attenuation dominates.
- Distance 1 km → 1,000 km: exponential EM attenuation in conductive water.
- Source level 170 dB (optimistic large transducer): still only 152 kbps at
  1,000 km acoustic with 11-minute latency.
- Pocket coupling (seismic): poor, modeled as no gain -> real-world worse.

## 7. Classification: REJECTED (falsified)

HYP-13 is **rejected** for the 1,000 km / 500 Mbps / <20 ms target:

- W1 EM-through-water: pure water (unrealistic — no continuous column
  between pocketed phones) still cannot support a phone-scale radiator
  (antenna/lambda << 1 at transparent frequencies); fresh water blocked
  beyond ~1 km; sea water completely opaque; body tissue opaque with
  severe dielectric loading.
- W2 underwater acoustic: 152 kbps at 1,000 km (0.03% of target),
  666,667 ms latency (13,300× over budget), AND requires prohibited
  acoustic transducers.
- W3 smartphone seismic: not detectable at 1,000 km (SNR −512 dB), kbps
  rates, poor pocket coupling.

None of the water mechanisms approaches 1,000 km / 500 Mbps / <20 ms
simultaneously.

## 8. Honest trade-off statement

Water does not solve the range/throughput/latency trilemma:

- EM through pure water: attenuation dominated; phone-scale antenna
  electrically infinitesimal at transparent frequencies; no continuous
  water path between pocketed phones anyway.
- EM through fresh water: blocked beyond ~1 km.
- Underwater acoustic: reaches 1,000 km but at 152 kbps with 11-minute
  latency and prohibited hardware.
- Body water (capacitive/galvanic/dielectric): centimeter-to-meter range
  only (HYP-03/HYP-04, prior work).

## 9. Reproducibility

- Model: `models/python/hx241_500mbps_water.py`
- Executed output: `models/python/hx241_500mbps_water_run1.json` (exit 0,
  Python 3.14.9, numpy/scipy available; no C++/Fortran compiler — Python
  used in supporting role per RULEBOOK)
- Constants: c = 299,792,458 m/s; k = 1.380649e-23 J/K; T = 290 K;
  MU0 = 4e-7*pi H/m; EPS0 = 8.8541878128e-12 F/m
- Water parameters documented above (not tuned)
- Seeds: none required (deterministic physical model, no Monte Carlo)

## Git state

Committed and pushed to `mission/smartphone-pocket-link` on
`https://github.com/saranmatsa/xpock.git` alongside
`models/python/hx241_500mbps_water.py` and its run output.
