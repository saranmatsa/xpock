# HYPOTHESIS HYP-02 — RESULTS AND CLASSIFICATION

## Mechanism under test
Amplitude-modulated (AM/ASK) magnetic induction via LRA voice coil at/near mechanical resonance (~135–235 Hz), received by magnetometer with envelope detection (rectify + moving average over ~1 carrier period + slicer).

## Model executed
`research/pocket-link/models/python/am_magnetic_model.py`
- AM carrier I(t) = I0*(1 + m*s(t))*cos(2*pi*f_c*t), s(t) in {-1,+1} NRZ
- Receiver: sampled at magnetometer ODR, rectify + moving-average envelope over ~1/f_c, slice per bit
- Earth DC offset + 3-axis Gaussian noise
- Sweep: f_c in {135,180,235} Hz, m in {0.3,0.6,1.0}, d in {1,3,5,8} cm, coil N=100 R=6mm I=200mA
- Magnetometers: AK0991x (100 Hz ODR), BMM350 (400 Hz ODR), AK09940A (2.5 kHz ODR)
- Carrier-resolvable rule: ODR >= 4*f_c (needed for envelope detection)

## Reproducible results (seed 7)

### Carrier resolvability (the decisive filter)
| Magnetometer | ODR | f_c=135 | f_c=180 | f_c=235 | AM viable? |
|---|---|---|---|---|---|
| AK0991x | 100 Hz | NO (0.74 spc) | NO (0.56 spc) | NO (0.43 spc) | NO |
| BMM350 | 400 Hz | NO (2.96 spc) | NO (2.22 spc) | NO (1.7 spc) | NO |
| AK09940A | 2500 Hz | YES (18.5 spc) | YES (13.9 spc) | YES (10.6 spc) | YES |

spc = samples per carrier period. Below ~4 samples/carrier, envelope detection is meaningless (aliasing).

### BER by magnetometer (all show SNR ~34.8 dB at 1 cm down to ~7.7 dB at 8 cm)

**AK0991x (100 Hz, NOT resolvable):** BER is essentially random — 0.4–0.6 at f_c=180/235 Hz across all distances; misleadingly "good" at f_c=135 Hz only because 135 Hz aliases with 100 Hz sampling to a spurious ~35 Hz beat that the slicer partially locks onto. At 8 cm: BER 0.07–0.09.

**BMM350 (400 Hz, NOT resolvable):** BER 0.2–0.6 across the board — essentially random. AM fails.

**AK09940A (2.5 kHz, resolvable):** BER = 0.0 at d<=5 cm for all f_c/m; at 8 cm BER 0.08–0.35 depending on f_c/m. AM works ONLY when ODR is high enough.

### Comparison to HYP-01 OOK (same coil/distance)
OOK (HYP-01) does NOT require resolving the carrier — it detects presence/absence of the field (slowly varying). So OOK works on 100–400 Hz ODR phones where AM fails. **AM is NOT strictly better than OOK; on common phones it is strictly worse.**

## Classification: REJECTED for ordinary smartphones / REQUIRING PHYSICAL VALIDATION only for rare high-ODR magnetometers

### Why rejected (general case)
HYP-02 is rejected as a general mechanism for ordinary smartphones because:
1. **Carrier aliasing:** The LRA carrier (135–235 Hz) exceeds what common magnetometer ODRs (100 Hz AK0991x, 400 Hz BMM350) can resolve. Envelope detection needs ODR >= ~4*f_c (540–940 Hz). Only the rare AK09940A (2.5 kHz) qualifies — not present in most phones.
2. **Simulated BER confirms:** non-resolvable cases give BER 0.2–0.6 (random), resolving case (AK09940A) gives BER=0 at d<=5 cm.
3. **OS API constraint:** same as HYP-01 — arbitrary AM waveform drive via vibrator API is generally unavailable.

### Narrow survival
If a phone happens to have an AK09940A-class magnetometer (2.5 kHz ODR) AND the LRA can be amplitude-modulated, HYP-02 achieves BER=0 at 1–5 cm. This is a narrow, hardware-dependent survival — not a general mechanism.

### Comparison verdict
HYP-01 OOK > HYP-02 AM on low-ODR phones (OOK doesn't need carrier resolution). HYP-02 only wins (if at all) on high-ODR phones where it can send more bits/symbol via amplitude levels.

## Supporting evidence (cited)
Shared NFMI prior art with HYP-01: MagneComm+ (110 bps, 10 cm), MagneComm (110 bps, 10 cm), Pulse (44 bps ASK at 0–0.6 cm), Biot-Savart smartphone verification, LRA resonance 135–235 Hz narrow band. [See HYP-01 results for full citations.]

## Contradicting / risks
- LRA narrow resonance ±2.5 Hz constrains f_c precisely; detuning kills field.
- ODR 100 Hz (AK0991x, most common) < 2*f_c → aliasing unavoidable.
- No OS API for arbitrary AM drive on LRA.

## Boundary / sensitivity / failure cases tested (simulation)
- f_c vs ODR: aliasing boundary clearly demonstrated (100/400 Hz fail, 2500 Hz works)
- m -> 0: no modulation, random BER
- d -> 8 cm: SNR drops, BER rises even on resolvable AK09940A
- Earth field: blocked by envelope detection (DC removed) — not a failure mode for AM specifically

## Next step
HYP-02 rejected for ordinary smartphones. Do not build the system on AM. Return to HYP-01 OOK (works on low-ODR) as the magnetic mechanism, and pursue HYP-03 capacitive body (nominal case supported) in parallel. Consider HYP-05 hybrid.
