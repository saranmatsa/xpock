# HYPOTHESIS HYP-01: MAGNETIC NEAR-FIELD INDUCTION (NFMI) VIA LRA VOICE COIL

## 1. Falsifiable hypothesis
**HYP-01:** A smartphone's internal haptic actuator (Linear Resonant Actuator, LRA) voice coil, driven with a time-varying current, produces an oscillating near-field magnetic field that is detectable by another smartphone's 3-axis magnetometer at pocket-to-pocket separation (approx. 1–10 cm, bodies intervening), sufficient to transfer information at a nonzero bit rate without any radio, speaker, screen, camera, microphone, or external hardware.

**Null hypothesis H0-01:** The magnetic field from an LRA voice coil driven within normal voltage/current limits falls below the magnetometer noise floor at pocket separation, OR the LRA cannot be driven with a data-carrying waveform via the standard vibrator API, so no information can be transferred.

**Falsification condition:** If the computed received field amplitude at the maximum pocket separation is below the magnetometer noise-equivalent field for ALL permissible drive currents and coil geometries, HYP-01 is rejected. If a detectable, modulable signal is measured/modeled above the noise floor, HYP-01 is supported (pending physical validation).

## 2. Physical mechanism and assumptions

### Mechanism (car-key / passive keyless entry analogy)
Automotive PKE systems generate a low-frequency (typically 125 kHz) LF magnetic field with a vehicle-mounted coil; the key fob measures the 3-axis field magnitude with a magnetometer to determine presence and range. Here the same near-field magnetic-induction principle is applied with phone-internal hardware:

- **Transmitter (Phone A):** The LRA voice coil is a coil of wire in a magnetic structure. Driving an alternating current I(t) through it produces a time-varying magnetic field B(t) in the vicinity (Biot-Savart / Ampere). Modulating I(t) (on/off keying or amplitude modulation) modulates B(t), encoding data.
- **Propagation:** Near-field (non-radiating) magnetic dipole field. In the quasi-static regime (f << c/d), B decays approximately as 1/d^3 with distance d from a small loop/magnetic dipole, faster than radiative 1/d but strong at cm scale. Magnetic fields penetrate the human body (mostly water, non-magnetic, relative permeability ~1) with negligible absorption at kHz frequencies — the body is approximately magnetically transparent, so pockets/bodies do not strongly shield.
- **Receiver (Phone B):** The 3-axis MEMS magnetometer (e.g., AKM AK0991x, Bosch BMM350) measures Bx, By, Bz. The total field magnitude |B| = sqrt(Bx^2+By^2+Bz^2) or a single axis is demodulated to recover the transmitted symbols. Earth's geomagnetic field (~25–65 µT) is a large DC offset that must be subtracted (baseline tracking) or differenced out.

### Assumptions
A1. The LRA voice coil can be driven with a time-varying current at an amplitude/rate permitted by the phone's haptic driver and OS vibrator API. (Real phones expose on/off, amplitude, duration, and predefined waveforms — arbitrary current waveform control may not be available. This is a key risk.)
A2. The magnetometer can be sampled at a rate sufficient to resolve the modulation (typical ODR 100–400 Hz; AK09940A up to 2.5 kHz but not in most phones).
A3. The two phones are in pockets on the same person or two people in contact/close proximity (d ~ 1–10 cm), bodies between them.
A4. Body tissues are non-magnetic (mu_r ~ 1) and low-loss at kHz; magnetic field passes through essentially unattenuated.
A5. Ambient magnetic noise (Earth field, ferromagnetic objects, motors, power-line 50/60 Hz) is quasi-static or narrowband and can be rejected by band-pass around the modulation frequency and baseline subtraction.
A6. Coil geometry: approximate the LRA voice coil as N turns of mean radius R carrying current I.

## 3. Supporting and contradicting evidence (cited)

Supporting:
- MagneComm+ (IEEE Trans. Mobile Computing 2023, Yichao Xue et al.): CPU electromagnetic-induction signals captured by magnetometers; ~10 cm range, ~110 bps normal mode, 17.28 kbps full-speed. Shows magnetometer-based near-field magnetic communication is viable between computing devices using only internal hardware. [https://yichao0319.github.io/assets/publications/tmc21_xue.pdf]
- MagneComm (MobiCom'17): magnetometer-based near-field communication, up to 110 bps within 10 cm. [https://yichao0319.github.io/assets/publications/mobicom17_pan.pdf]
- Pulse (Ubicomp'14): solenoid-driven magnetic field + smartphone magnetometer, 44 bps at 0–0.6 cm. Shows smartphone magnetometer can decode ASK magnetic pulses. [https://www.jorgegoncalves.com/docs/ubicomp14c.pdf]
- Automotive PKE (Microchip application note): 125 kHz LF magnetic field from vehicle coil, 3-axis magnetometer in fob measures field for presence/range. Direct car-key analogy. [Microchip AN "Optimizing Passive Keyless Entry System Performance"]
- Biot-Savart law verified with smartphone magnetometer (FizziQ; IOP Measurement Science & Technology): smartphone magnetometers (~0.1 µT sensitivity) measure coil magnetic fields linearly with current. [fizziq.org; iopscience.iop.org 10.1088/1361-6552/aa83e3]
- Google AI blog: LRA mass loading by contact changes velocity — LRA is electromechanically coupled to its environment. [research.google/blog "Haptics with Input"]
- LRA specs: resonant 135–235 Hz, X-axis mass 3–5.8 g, 1.4–1.9 Gpp @ 2 Vrms. [jonesconsortium.com smartphone vibration motor]

Contradicting / risks:
- LRA is driven by a haptic driver IC (e.g., DRV2605) over I2C, not directly by the CPU. The OS vibrator API typically offers on/off, amplitude, duration, and canned waveforms — NOT arbitrary current waveform synthesis at a chosen carrier. Modulating data may be limited to OOK (vibrate on/off) or amplitude stepping. **This may reduce HYP-01 to very low bandwidth OOK.**
- LRA has a narrow resonance (±2.5 Hz or less); driving off-resonance sharply weakens field. Carrier constrained to ~135–235 Hz.
- Magnetometer ODR on common phones (AK0991x) is ~100 Hz; Nyquist limits usable modulation bandwidth to <50 Hz unless burst-mode/high-res (8–100 Hz) is used.
- Earth's field (25–65 µT) dwarfs the coil signal (nT–µT scale at cm); requires careful baseline subtraction and shielding rejection.
- Phone-to-phone through bodies: no published experiment exactly matches two pocketed phones via LRA+ magnetometer; the closest prior art uses external solenoids or dedicated coils. Physical validation required.

## 4. Mathematical model

Treat the LRA voice coil as a circular loop (N turns, mean radius R) carrying current I(t). Magnetic field on the loop axis at distance d:

    B_axis(d) = mu0 * N * I * R^2 / (2 * (R^2 + d^2)^(3/2))          [axial, on-axis]

Off-axis / general dipole approximation for d >> R:

    |B(d)| ~ mu0 / (4*pi) * |m| / d^3 * sqrt(1 + 3 cos^2 theta)     [magnetic dipole]
    where m = N * I * A = N * I * pi * R^2 (magnetic moment)

Field at receiver magnetometer (3-axis): vector sum of contributions; orientation factor sqrt(1+3 cos^2 theta) ranges 1 (equatorial) to 2 (axial).

Received signal after baseline subtraction: B_sig(d) = B_tx(d) - B_earth (vector). Detectable if |B_sig| > k * B_noise where B_noise = magnetometer noise-equivalent field (rms) and k = detection SNR threshold (e.g., k=5 for reliable detection).

SNR(d) = |B_tx(d)| / B_noise. Communication requires SNR > threshold over symbol duration.

Link constraint (Nyquist): symbol rate R_s < f_s/2 where f_s = magnetometer ODR. With OOK at carrier f_c (~LRA resonance), need f_s > 2*f_c to sample the carrier envelope, or use envelope detection.

### Implementation parameters (documented, not hardcoded to force success)
- mu0 = 4*pi*1e-7 H/m (exact physical constant)
- N, R, I_max: LRA coil parameters (to be swept, not fixed to one value)
- B_noise: 190 nT rms (BMM350 x/y) or 0.15 µT/LSB AK0991x; swept
- d: 0.01–0.10 m (pocket range)
- f_c: 135–235 Hz (LRA resonance)
- f_s: 100–400 Hz (magnetometer ODR)

## 5. Implementation
Model in `models/python/magnetic_channel_model.py`. Compute B_tx(d) over sweeps of N, R, I, d; compare to B_noise; compute SNR; determine maximum reliable range; simulate OOK bit transmission with AWGN + Earth-field offset + baseline subtraction; measure BER vs. SNR.

## 6. Boundary / sensitivity / failure cases
- d -> 0 (phones touching): near-field strong, but coil may saturate sensor
- d large: 1/d^3 decay, SNR -> 0
- I -> 0: no signal
- Orientation worst-case (equatorial, factor 1 vs axial factor 2)
- Earth field present vs subtracted vs not subtracted
- Magnetometer noise low (BMM350 190 nT) vs high (AK0991x 150 nT/LSB -> quantization)
- ODR 100 Hz vs 400 Hz vs 2.5 kHz effect on max symbol rate
- 50/60 Hz power-line interference near LRA band

## 7. Recording
Code, parameters, seeds, outputs, and reproducible results logged per run. Classification: supported / rejected / inconclusive / requiring physical validation.

## 8. Conclusion
Pending model execution.
