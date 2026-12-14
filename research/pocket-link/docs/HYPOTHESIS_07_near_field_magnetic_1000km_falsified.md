# HYPOTHESIS HYP-07 — NEAR-FIELD MAGNETIC INDUCTION EXTENDED TO 1,000 KM: FALSIFIED FOR LONG RANGE

## 1. Falsifiable hypothesis
**HYP-07:** Near-field magnetic induction (LRA voice coil → 3-axis magnetometer), extended beyond centimeter scale, can form a direct ≥1,000 km link between two pocketed smartphones at nonzero throughput.

**Null hypothesis H0-07:** The 1/d³ decay of the near-field magnetic dipole field makes the received field below the magnetometer noise floor (0.15–0.19 µT) at distances far below 1 km, so no link is possible at 1,000 km.

**Falsification condition:** If the modeled B-field at 1,000 km is below the magnetometer noise floor (and below 1 µT reference) for all permissible coil parameters (turns, radius, current), HYP-07 is rejected for long range. Near-range (centimeter) operation remains as established in HYP-01.

## 2. Physical mechanism and assumptions

Mechanism: time-varying current in LRA voice coil produces oscillating near-field magnetic dipole field. On-axis field:
    B = mu0 * N * I * R^2 / (2 * (R^2 + d^2)^(3/2))   [tesla]
For d >> R: B ~ mu0 * N * I * pi * R^2 / (2 * d^3)  (1/d^3 dipole decay).

Receiver: 3-axis magnetometer with noise floor 0.15–0.19 µT (AK0991x / BMM350). Detection requires B > ~5x noise (SNR ≥ 5) per HYP-01.

Assumptions:
- A1. Coil parameters swept: N = 50–200 turns, R = 3–10 mm, I = 100–400 mA (documented LRA ranges, not tuned).
- A2. Body non-magnetic (mu_r ~ 1), no absorption — optimistic for magnetic.
- A3. Detection floor 1 µT reference (conservative vs actual 0.15–0.19 µT noise).
- A4. Earth's geomagnetic field (~25–65 µT) subtracted via baseline — does not help the 1/d³ signal decay.

## 3. Supporting and contradicting evidence

Supporting (short range, from HYP-01):
- At 1 cm: B = 285 µT, easily detectable (SNR ~1500x noise).
- At 5 cm: B = 3.5 µT, detectable.
- At 10 cm: B = 0.45 µT, below noise — borderline.

Contradicting (long range):
- Magnetic dipole field decays as 1/d³ — vastly faster than far-field 1/d².
- Established near-field physics: inductive coupling range is comparable to antenna/coil size (centimeters to meters), not kilometers.

## 4. Mathematical model
`models/python/link_budget_1000km.py` — `near_field_magnetic_db_attenuation()` computes exact on-axis B-field and attenuation vs 1 µT reference.

## 5. Executed results (N=100, R=6 mm, I=200 mA, f=180 Hz)
| Distance | B-field (µT) | Attenuation vs 1 µT | Detectable (>1 µT)? |
|---|---|---|---|
| 1 cm (0.00001 km) | 285.2 | +49.1 dB | YES |
| 5 cm | 3.54 | +11.0 dB | YES |
| 10 cm (0.0001 km) | 0.45 | -6.9 dB | NO |
| 0.5 m | 0.0036 | -48.8 dB | NO |
| 1 m | 0.00045 | -66.9 dB | NO |
| 10 m | 4.5e-7 | -126.9 dB | NO |
| 100 m | 4.5e-10 | -186.9 dB | NO |
| 1 km | 4.5e-13 | -246.9 dB | NO |
| 1,000 km | 4.5e-22 | -426.9 dB | NO |

At 1,000 km: B = 4.5 × 10⁻²² µT — below detection by ~427 dB (17+ orders of magnitude below even a generous 1 µT floor, and ~400 dB below the actual 0.19 µT noise floor).

Sweep over N ∈ {50,100,200}, R ∈ {3,6,10} mm, I ∈ {100,200,400} mA: no combination brings 1 km (let alone 1,000 km) above 1 µT. Maximum detectable range is ~5–10 cm.

## 6. Boundary / sensitivity / failure cases
- d → 0 (touching): strong field, but practical coupling limited by coil geometry.
- d ≥ 10 cm: below magnetometer noise for nominal coil.
- Higher current/turns/radius: improves range only modestly (still centimeter-to-decimeter scale).
- 1/d³ decay: doubling distance reduces field 8×; 1,000 km is 10^5× farther than 1 cm → field reduced 10^15×.

## 7. Classification: REJECTED for 1,000 km / long range

HYP-07 is **rejected** for long-range operation. Near-field magnetic induction is fundamentally a centimeter-to-decimeter technology (1/d³ decay). It cannot reach 1,000 km. This confirms HYP-01's cm-scale result and extends it: magnetic NFMI is viable only at pocket-proximity, not network range.

Near-range magnetic (HYP-01) remains valid as a short-range (≤10 cm) mechanism, but it is irrelevant to the 1,000 km hop target.

## 8. Honest trade-off statement
- Near-field magnetic: excellent at 1–10 cm (HYP-01 BER=0), zero range at ≥1 m.
- Far-field EM (HYP-06): reaches kilometers at low throughput, fails at 1,000 km / 500 Mbps.
- There is a hard gap: no internal-smartphone EM mechanism bridges centimeters to 1,000 km at 500 Mbps.
