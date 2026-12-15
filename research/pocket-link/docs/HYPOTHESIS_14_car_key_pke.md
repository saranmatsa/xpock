# HYPOTHESIS HYP-14 — CAR-KEY / PKE FIELD-INTERACTION ANALOGY: VERIFIED PHYSICS, CM-TO-METER ONLY

## 1. Falsifiable hypothesis

**HYP-14:** The car-key / passive-keyless-entry (PKE) field-interaction
analogy — a phone's internal LRA voice coil driven as an LF magnetic
near-field source coupling to another phone's 3-axis magnetometer (or an
internal passive LC resonator) — can extend inductive/magnetic coupling
beyond centimeter scale toward a direct ≥1,000 km link at ≥500 Mbps.

**Null hypothesis H0-14:** Automotive PKE uses a 125 kHz LF magnetic near
field with range ~0.3–1 m because the wavelength (2.4 km) is vastly larger
than the coil (electrically tiny radiator) and mutual inductance / coupling
coefficient decay as 1/d^3; significant coupling occurs only at d comparable
to coil size. Resonant Q-factor boost multiplies an already-below-noise
field at meter scale and cannot reach 1,000 km.

**Falsification condition:** If the modeled coupling coefficient, induced
voltage, B-field, and maximum detectable range at 125 kHz LF (and across the
LRA resonance band 135–235 Hz) fall below the magnetometer noise floor well
before 1,000 km for all permissible coil parameters (turns, radius, current,
Q-factor), HYP-14 is rejected for long range.

## 2. Physical mechanism and assumptions

Mechanism: time-varying current in a transmit loop (phone LRA voice coil, or
car PKE LF antenna) produces an oscillating near-field magnetic dipole field.
A receive loop (or magnetometer) couples via mutual inductance M.

Equations (standard EM / inductive power transfer theory):
- Small-loop on-axis B-field (Biot-Savart):
    B = mu0 * N * I * R^2 / (2 (R^2 + d^2)^(3/2))  [tesla]
    For d >> R: B ~ mu0 * N * I * pi * R^2 / (2 d^3)  (1/d^3 dipole decay)
- Mutual inductance between two coaxial loops (d >> R):
    M = mu0 * pi * N1 * N2 * R1^2 * R2^2 / (2 d^3)
- Coupling coefficient: k = M / sqrt(L1 * L2)
- Self-inductance of single-layer loop (Wheeler-like):
    L ~ mu0 * N^2 * R * (ln(8R/r_wire) - 2)
- Q-factor: Q = 2 * pi * f * L / R (bounded by coil wire resistance)
- Induced open-circuit voltage: V = 2 * pi * f * M * I_tx

Assumptions (legitimate, documented, not tuned):
- A1. Phone-scale loop: N=100 turns, R=6 mm, wire resistance 5 ohm (nominal
  phone LRA estimate).
- A2. Car-scale PKE reference loop: N=50 turns, R=15 cm (car LF antenna),
  wire resistance 0.5 ohm; fob loop N=20, R=2 cm, resistance 0.2 ohm.
- A3. PKE LF carrier f = 125 kHz (wavelength 2.4 km); also swept across
  LRA resonance band 135–235 Hz.
- A4. TX current 200 mA (nominal phone LRA drive).
- A5. Magnetometer noise floor 0.15–0.19 µT (AK0991x / BMM350); detection
  floor 1 µT conservative reference.
- A6. Body non-magnetic (mu_r ~ 1), no absorption — optimistic for magnetic.

## 3. Supporting and contradicting evidence (cited)

Supporting (short range, cm-to-meter):
- Automotive PKE 125 kHz LF magnetic + 3-axis magnetometer — Microchip
  application note; PKE wake-up range ~0.3–1 m.
- MagneComm / MagneComm+ / Pulse: magnetometer NFMI 10 cm / 44–110 bps
  (MobiCom'17, IEEE TMC 2023, Ubicomp'14).
- Biot-Savart smartphone magnetometer verification (~0.1 µT) — FizziQ;
  IOP MST 10.1088/1361-6552/aa83e3.
- Magnetometer specs: AK0991x (0.15 µT/LSB, 100 Hz), BMM350 (190 nT,
  400 Hz), AK09940A (40 nT, 2.5 kHz) — AKM/Bosch datasheets.

Contradicting (long range):
- Magnetic dipole field decays as 1/d^3 — vastly faster than far-field 1/d^2.
- Established near-field physics: inductive coupling range is comparable to
  coil/antenna size (centimeters to ~1 meter for car-scale), not kilometers.
- Q-factor boost: Q multiplies voltage linearly but the underlying field
  decays as 1/d^3; at d >> coil size, k → 0 and Q cannot compensate.

## 4. Mathematical model

`models/python/hx241_500mbps_carkey_pke.py`
- loop_inductance_h, mutual_inductance_coaxial_loops, coupling_coefficient,
  q_factor, evaluate_pke (B-field, coupling, mutual inductance, induced
  voltage, equivalent B-field, SNR vs magnetometer noise, throughput bound),
  max_inductive_range (bisection on distance), sweep_q_factor_boost,
  pke_reference_summary.

## 5. Implementation and executed results

`models/python/hx241_500mbps_carkey_pke.py` executed; output in
`hx241_500mbps_carkey_pke_run1.json`. Sweep: distance {1 cm … 1,000 km} x
config {phone-phone, car-key-PKE} at f = 125 kHz; Q-factor boost sweep at
1 m distance (RX wire resistance 0.01–100 ohm).

### Car-key/PKE reference (verified physics)

| Parameter | Value |
|---|---|
| LF carrier | 125 kHz |
| Wavelength | 2,398 m (2.4 km) |
| Typical wake-up range | 0.3–1 m |
| Mechanism | 125 kHz LF magnetic near field from car antenna wakes passive LC transponder in key fob; fob replies via UHF (~315/433 MHz) |

### Results: phone-phone inductive coupling vs distance

At d = 1 m, phone-scale coils: B-field below magnetometer noise (SNR ≈ −52 dB),
induced voltage ≈ 4 µV (Q boost from 1.5 to 15× does not change detectable
outcome — field already below noise). Maximum detectable range phone-phone:
**7.65 cm** (nominal coil, AK09940A best-case magnetometer). Aggressive coil
(500 turns, 20 mm, 1 A): max range **0.50 m** — still 2 million× short of
1,000 km.

### Q-factor boost test (at 1 m, already beyond phone near-field)

| RX wire resistance | Q-factor rx | RX voltage (µV) | SNR (dB) | Detectable |
|---|---|---|---|---|
| 0.01 ohm | ~1500 | 4.02 | −52.5 | NO |
| 0.1 ohm | ~152 | 4.02 | −52.5 | NO |
| 5 ohm | ~15 | 4.02 | −52.5 | NO |
| 100 ohm | ~1.5 | 4.02 | −52.5 | NO |

Q-factor boost raises voltage linearly but the underlying field is already
below the magnetometer noise floor at 1 m — Q cannot overcome 1/d^3 decay.
(Note: induced voltage is set by M*I_tx at fixed TX; Q affects loaded
response but the open-circuit coupling is distance-limited.)

## 6. Boundary / sensitivity / failure cases tested

- Coil parameters N ∈ {50,100,200,500}, R ∈ {3,6,10,20} mm, I ∈ {100,200,400,1000} mA
  at d = 1,000 km: **none detectable** — B-field below noise by hundreds of dB.
- d → 0 (touching coils): strong coupling, but practical range limited to
  coil scale (cm-to-meter).
- d ≥ 1 m: below magnetometer noise for phone-scale coils.
- Q-factor sweep 1.5–1500: no detectable outcome at 1 m.
- Car-scale PKE loops: extend to ~1 m (matching documented PKE range) but
  still 1,000× short of 1,000 km.

## 7. Classification: REJECTED for 1,000 km / long range

HYP-14 is **rejected** for the 1,000 km / 500 Mbps / <20 ms target:

- Car-key/PKE analogy confirmed, not refuted: magnetic near-field inductive
  coupling is a proximity technology (sub-meter to ~meter), not a km-scale
  link.
- 125 kHz wavelength 2.4 km >> coil size → electrically tiny radiator, poor
  radiation/coupling.
- Mutual inductance and coupling coefficient decay as 1/d^3; significant
  coupling only within ~1 m (car-scale) or ~5–50 cm (phone-scale).
- Resonant Q-factor boost cannot extend to 1,000 km because the underlying
  field decays as 1/d^3 and is below noise at meter scale.
- Throughput bound: LF carrier, symbol rate << f, magnetometer ODR caps symbol
  rate at ~hundreds of Hz → far below 500 Mbps regardless of range.

The car-key/PKE analogy is a valid short-range (cm-to-meter) proximity
mechanism (device pairing, touch-based exchange), consistent with HYP-01
(magnetic NFMI). It is irrelevant to the 1,000 km hop target.

## 8. Honest trade-off statement

- Near-field magnetic inductive coupling (car-key/PKE analogy): excellent at
  cm-to-meter (proximity, device pairing), zero usable range at ≥1 m for
  phone-scale coils.
- The 1/d^3 decay is fundamental — no resonance, Q-factor, or coil parameter
  within smartphone constraints changes the distance scaling.
- There is no bridge from centimeter-scale magnetic coupling to 1,000 km
  using internal smartphone hardware.

## 9. Reproducibility

- Model: `models/python/hx241_500mbps_carkey_pke.py`
- Executed output: `models/python/hx241_500mbps_carkey_pke_run1.json` (exit 0)
- Constants: c = 299,792,458 m/s; MU0 = 4e-7*pi H/m
- PKE LF carrier 125 kHz, wavelength 2,398 m
- Deterministic physical model; no Monte Carlo, no seeds required

## Git state

Committed and pushed to `mission/smartphone-pocket-link` on
`https://github.com/saranmatsa/xpock.git` alongside
`models/python/hx241_500mbps_carkey_pke.py` and its run output.
