# HYPOTHESIS HYP-01 — RESULTS AND CLASSIFICATION

## Mechanism under test
Magnetic near-field induction (NFMI), car-key/PKE analogy: phone A drives its internal LRA voice coil with modulated current; phone B's 3-axis magnetometer senses the oscillating near-field B-field.

## Model executed
`research/pocket-link/models/python/magnetic_channel_model.py`
- Biot-Savart loop-axis field + magnetic-dipole off-axis field
- Receiver: 3-axis magnetometer with documented noise floor (BMM350 190 nT, AK0991x 0.15 uT/LSB, AK09940A 40 nT rms)
- Earth's geomagnetic field offset (45 uT nominal, 25-65 uT range) with baseline subtraction
- OOK bit transmission, per-symbol mean decision, threshold = 5 x noise
- Sweep: N in {50,100,200}, R in {3,6,10} mm, I in {100,200,400} mA, d in {1,2,3,5,8} cm

## Reproducible results (seed 42, BMM350 400 Hz ODR unless noted)

### Range sweep — maximum distance where SNR >= 5 (detectable)
| Magnetometer | ODR | Noise (uT) | N | R (mm) | I (mA) | Max reliable range | SNR @ 1 cm | B_tx @ 1 cm (uT) |
|---|---|---|---|---|---|---|---|---|
| BMM350 | 400 Hz | 0.190 | 50 | 6 | 100 | 0.049 m | 595 | 113.1 |
| BMM350 | 400 Hz | 0.190 | 50 | 6 | 200 | 0.061 m | 1190 | 226.2 |
| BMM350 | 400 Hz | 0.190 | 50 | 6 | 400 | 0.077 m | 2381 | 452.4 |
| BMM350 | 400 Hz | 0.190 | 100 | 6 | 200 | 0.077 m | 2381 | 452.4 |
| BMM350 | 400 Hz | 0.190 | 200 | 10 | 200 | 0.138 m | 13228 | 2513.3 |
| AK0991x | 100 Hz | 0.150 | 50 | 6 | 200 | 0.067 m | 1508 | 226.2 |
| AK0991x | 100 Hz | 0.150 | 200 | 10 | 400 | 0.188 m | 33510 | 5026.5 |
| AK09940A | 2500 Hz | 0.040 | 200 | 10 | 400 | 0.200 m* | 125664 | 5026.5 |

*AK09940A entries hit the sweep upper bound (0.20 m), so true max range may be larger.

### OOK BER sweep (200-bit pseudorandom payload, 10 samples/symbol)
| d (cm) | I (mA) | N | SNR (dB) | BER | errors/bits |
|---|---|---|---|---|---|
| 1 | 100-400 | 100-200 | 30.8-39.8 | 0.0 | 0/200 |
| 2 | 100-400 | 100-200 | 21.7-30.8 | 0.0 | 0/200 |
| 3 | 100-400 | 100-200 | 16.4-25.5 | 0.0 | 0/200 |
| 5 | 100-400 | 100-200 | 9.8-18.8 | 0.0 | 0/200 |
| 8 | 100 | 100 | 3.7 | 0.435 | 87/200 |
| 8 | 400 | 200 | 12.7 | 0.0 | 0/200 |

Interpretation: at pocket-relevant separations of 1-5 cm, simulated BER = 0 with >= 9.8 dB SNR across all coil configs. At 8 cm, marginal (BER 0.435 below ~9.7 dB SNR, BER=0 above).

## Classification: REQUIRING PHYSICAL VALIDATION (simulation-supported, engineering assumption unverified)

### Why not "supported"
The underlying physics (Biot-Savart magnetic induction from a current-carrying coil; magnetometer detection) is ESTABLISHED and verified with smartphone magnetometers (FizziQ; IOP MST 10.1088/1361-6552/aa83e3). The link budget is POSITIVE at 1-5 cm given generous coil assumptions. HOWEVER:

**Critical unverified assumption A1:** Whether a real phone's LRA voice coil can be driven with an arbitrary, data-carrying current waveform at ~135-235 Hz via the OS vibrator API. In production phones the LRA is driven by a haptic driver IC (e.g., DRV2605) over I2C; the OS exposes on/off, amplitude, duration, and canned waveforms — NOT direct current synthesis. If only on/off keying is available, HYP-01 collapses to very low-bandwidth OOK (~tens of bps at best, bounded by 100-400 Hz magnetometer ODR / 2).

**Critical unverified assumption A2:** Actual LRA coil parameters (turn count N, radius R, max current I) are proprietary and not publicly specified for phone LRAs. My sweep (N=50-200, R=3-10 mm, I=100-400 mA) is an engineering guess; the real coil could be weaker, shifting range down.

**Critical unverified assumption A3:** Magnetometer ODR on common phones (AK0991x ~100 Hz) bounds symbol rate to <50 Hz (Nyquist), limiting throughput.

### Supporting evidence (cited)
- MagneComm+ (IEEE TMC 2023): CPU EMI + magnetometer, ~10 cm / 110 bps. [tmc21_xue.pdf]
- MagneComm (MobiCom'17): magnetometer NFMI, 110 bps within 10 cm. [mobicom17_pan.pdf]
- Pulse (Ubicomp'14): solenoid + smartphone magnetometer, 44 bps at 0-0.6 cm. [ubicomp14c.pdf]
- Automotive PKE: 125 kHz LF magnetic field + 3-axis magnetometer in fob. [Microchip AN]
- Biot-Savart verified with smartphone magnetometer (~0.1 uT sensitivity). [FizziQ; IOP MST 10.1088/1361-6552/aa83e3]

### Contradicting / risks
- LRA driver IC + OS API restrict arbitrary waveform synthesis (may limit to OOK).
- LRA narrow resonance (+-2.5 Hz) constrains carrier to ~135-235 Hz.
- Earth field (25-65 uT) dwarfs coil signal (nT-uT at cm); baseline subtraction required.
- No published experiment: two pocketed phones via internal LRA + magnetometer. Closest prior art uses external solenoids or dedicated coils.

### Next step
HYP-01 remains requiring physical validation: (a) confirm LRA drive capability on a real phone, (b) measure actual coil parameters, (c) perform pocket-to-pocket over-the-air test. Until then, treat the positive link budget as a simulation prediction, not demonstrated operation.

## Boundary / sensitivity / failure cases tested (simulation)
- d -> 0: strong field, but dipole approx borderline at d~R
- d large: 1/d^3 decay, SNR -> 0, BER rises
- Orientation: axial (factor 2) vs equatorial (factor 1); worst-case equatorial halves range
- Earth field present vs subtracted: subtraction essential for detection
- Magnetometer noise: BMM350 (190 nT) vs AK0991x (150 nT/LSB) vs AK09940A (40 nT)
- ODR 100 vs 400 vs 2500 Hz: bounds max symbol rate
- 50/60 Hz power-line interference near LRA band: not modeled (failure case open)
