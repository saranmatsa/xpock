# HYPOTHESIS HYP-02: AMPLITUDE-MODULATED MAGNETIC INDUCTION (AM/ASK) VIA LRA AT RESONANCE

## 1. Falsifiable hypothesis
**HYP-02:** Driving a smartphone's internal LRA voice coil with an amplitude-modulated current at/near its mechanical resonance (~135–235 Hz), and demodulating the received magnetometer field with an envelope detector, yields a higher information rate and better noise immunity than HYP-01's pure on/off keying at pocket-to-pocket separation, using only internal hardware (LRA + magnetometer).

**Null hypothesis H0-02:** The LRA's narrow resonance (±2.5 Hz), the magnetometer's low ODR (100–400 Hz), and the OS vibrator API's lack of arbitrary waveform control prevent meaningful AM demodulation; HYP-02 performs no better than HYP-01 OOK in practice.

**Falsification condition:** If the simulated AM BER at the maximum reliable range is worse than OOK for the same SNR, OR the required modulation bandwidth exceeds the magnetometer Nyquist limit (ODR/2) for any non-trivial rate, HYP-02 is rejected. If AM achieves lower BER than OOK at equal SNR within the LRA resonance band and ODR bound, HYP-02 is supported (pending physical validation).

## 2. Physical mechanism and assumptions

### Mechanism
Same NFMI physics as HYP-01 (Biot-Savart / magnetic dipole from LRA voice coil). Instead of OOK (current fully on or fully off), the drive current is amplitude-modulated:

    I(t) = I_dc * [1 + m * s(t)] * cos(2*pi*f_c*t)

where f_c is at/near LRA resonance, m = modulation index (0<m<=1), s(t) in [-1,+1] is the baseband message (e.g., bipolar NRZ). The receiver magnetometer measures |B(t)|, and an envelope detector (rectify + low-pass / moving average over ~1/f_c) recovers s(t), which is then sliced to bits.

### Assumptions
A1. LRA can be driven with an amplitude-modulated waveform at f_c (~135–235 Hz) within driver/OS limits (same API risk as HYP-01).
A2. Magnetometer ODR (100–400 Hz) supports envelope detection of a ~135–235 Hz carrier (needs ODR >> f_c to resolve the envelope; 400 Hz ODR gives ~1.7–3 samples/carrier — marginal; AK09940A 2.5 kHz ODR much better).
A3. Body non-magnetic; field passes through pockets/bodies unattenuated (same as HYP-01).
A4. Envelope detection rejects Earth's DC field and out-of-band noise.
A5. Modulation bandwidth B_msg must satisfy B_msg < ODR/2 and the carrier f_c must be < ODR/2 to avoid aliasing — but f_c ~ 135–235 Hz already approaches/exceeds ODR/2 for 100 Hz ODR phones. **This is the core tension.**

## 3. Supporting and contradicting evidence (cited)

Supporting (shared with HYP-01):
- MagneComm+ / MagneComm: magnetometer NFMI, 110 bps within 10 cm using CPU EMI. [tmc21_xue.pdf; mobicom17_pan.pdf]
- Pulse: solenoid + smartphone magnetometer ASK, 44 bps. [ubicomp14c.pdf]
- Biot-Savart verified with smartphone magnetometer. [FizziQ; IOP MST 10.1088/1361-6552/aa83e3]
- LRA resonance 135–235 Hz, narrow band. [jonesconsortium.com; Android developer FOAM docs]

Contradicting / risks (specific to HYP-02):
- **ODR vs carrier:** AK0991x ODR ~100 Hz < 2*f_c (270–470 Hz) → carrier aliasing; envelope detection unreliable. Only AK09940A (2.5 kHz) or BMM350 (400 Hz, marginal) are viable.
- LRA resonance ±2.5 Hz: carrier must be tightly locked to f_c; detuning sharply reduces field.
- OS vibrator API: amplitude control may be coarse (few levels) or absent; arbitrary AM waveform unlikely.
- AM requires continuous drive (higher power, thermal) vs OOK's burst drive.

## 4. Mathematical model

Same B_tx(d) field as HYP-01. Transmitted current:
    I(t) = I0 * (1 + m * s(t))  [envelope form, f_c implicit]
Received envelope after rectify + low-pass:
    E(t) = k * B_tx(d) * (1 + m * s(t)) + noise_envelope(t)
Bit decision: E(t) > E_threshold -> '1', else '0'.
BER for bipolar NRZ ASK in AWGN (envelope domain):
    BER = Q( sqrt(2) * m * B_tx / (2 * B_noise_env) )  approx, where Q is Gaussian tail.

Symbol rate bound: R_s < min(ODR/2, f_c/2) — must oversample carrier for envelope.

Sweep: m in {0.3, 0.6, 1.0}, f_c in {135, 180, 235} Hz, ODR in {100, 400, 2500} Hz, d in {1,3,5,8} cm, I in {100,200,400} mA.

## 5. Implementation
Model in `models/python/am_magnetic_model.py`. Simulate AM transmission: carrier at f_c, message NRZ bits, envelope detection via moving average over ~1/f_c, slicer, BER vs SNR. Compare AM vs OOK (from HYP-01) at equal SNR.

## 6. Boundary / sensitivity / failure cases
- m -> 0: no modulation, BER -> 0.5
- m = 1 (100% modulation): envelope hits zero on '0', like OOK
- f_c near ODR/2: aliasing, envelope distortion
- ODR 100 Hz: cannot resolve 135+ Hz carrier -> AM fails
- Detuning from LRA resonance: field drops sharply
- Earth field: removed by envelope detection (DC blocked)

## 7. Recording
Code, parameters, seeds, outputs. Classification: supported / rejected / inconclusive / requiring physical validation.

## 8. Conclusion
Pending model execution.
