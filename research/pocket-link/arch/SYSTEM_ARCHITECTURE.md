# POCKET-LINK SYSTEM ARCHITECTURE & LINK BUDGET

## Status
Target architecture for HX-241 foundational medium. NOT an achieved result. Every mechanism below is classified: HYP-01 (simulation-supported, requiring physical validation), HYP-03 (nominal supported, worst-case fails, requiring physical validation), HYP-02/HYP-04 (rejected).

All work preserved under `research/pocket-link/` on branch `mission/smartphone-pocket-link`.

## Design constraints (absolute)
- Two ordinary smartphones, both inside pockets (on body or across bodies).
- ONLY existing internal phone hardware: CPU, GPU, transistors, memory, and permitted built-in components.
- Permitted built-in transducers identified by research: **3-axis magnetometer** (receive), **LRA/ERM haptic actuator voice coil** (transmit magnetic), **internal conductors** (chassis / touch-sense layer / USB shield) for capacitive body coupling (receive body potential).
- PROHIBITED: cameras, flashlights, screens, speakers, microphones, external devices/attachments.
- A server may assist computation but must NEVER relay the communication.
- No TCP/IP/UDP/QUIC/WebRTC/libp2p/HTTP/DNS/cellular/Wi-Fi/Bluetooth (carrier-agnostic, HX-241 requirement).

## Selected transducers (after hypothesis screening)

| Role | Primary channel | Secondary channel | Excluded |
|---|---|---|---|
| Transmit | LRA voice coil (magnetic NFMI, OOK) | Internal conductor at AC (capacitive body) | Galvanic (HYP-04 rejected — no electrodes + safety limit) |
| Receive | 3-axis magnetometer | Internal conductor sensing body potential | AM (HYP-02 rejected — carrier aliasing on 100–400 Hz ODR) |

**Primary = magnetic NFMI (HYP-01):** works across air (no body required), body is magnetically transparent, 3-axis magnitude handles orientation, range ~3–7 cm nominal (simulation), symbol rate bounded by magnetometer ODR/2 (~50 bps at 100 Hz ODR).

**Secondary = capacitive body (HYP-03):** orientation-insensitive, up to ~1 m body path nominal, but clothing/contact-sensitive (worst-case fails). Useful when both phones share a body.

**Hybrid (HYP-05):** selection combining — receiver uses whichever channel has higher instantaneous SNR; extends availability where failure modes are uncorrelated.

## Link budget (simulation values, NOT hardware measurements)

### Magnetic NFMI (HYP-01 OOK), BMM350 (190 nT rms noise, 400 Hz ODR)
Coil N=100, R=6 mm, I=200 mA (nominal phone LRA estimate):

| Separation | B_tx (µT) | SNR (dB) | OOK BER (200 bits, seed 42) | Verdict |
|---|---|---|---|---|
| 1 cm | 226.2 | 27.7 | 0/200 (0.0) | works |
| 2 cm | 28.3 | 21.7 | 0/200 | works |
| 3 cm | 8.4 | 16.4 | 0/200 | works |
| 5 cm | 2.0 | 12.8 | 0/200 | works |
| 8 cm | 0.45 | 3.7 | 87/200 (0.435) | marginal/fails |

Max reliable range (SNR≥5): ~6.1 cm (N=100, R=6 mm, I=200 mA). Up to ~14 cm with optimistic coil (N=200, R=10 mm, I=400 mA).

### Capacitive body (HYP-03), nominal
V_tx=1 V, f=500 kHz, L=0.5 m, A_body=0.02 m², C_tx=C_rx≈13 pF: Vrx=62.3 mV, body current=26 µA, SNR vs 1 mV = 62×, safe. Works.

### Capacitive body worst case (tornado, all adverse)
Vrx=5.14 µV < 1 mV threshold → fails. Not robust.

## Receiver chain (explicit, per RULEBOOK — not "magic complex field access")

**Magnetic receiver:**
1. Physical field at receiver: B_earth (25–65 µT DC) + B_tx(d) (nT–µT)
2. Detection: 3-axis magnetometer samples |B| at ODR
3. Measurement: subtract running baseline (Earth field estimate)
4. Detector: envelope / magnitude, threshold = k × noise (k=5)
5. Sampling: one symbol per N samples (N = ODR / target_baud)
6. Noise: Gaussian per axis, combined in magnitude
7. Calibration: baseline tracking to reject Earth field drift
8. Reconstruction: bit decision |B_sig| > threshold
9. Feature: none needed (OOK presence/absence)
10. Classification: OOK slicer → bits

**Capacitive body receiver:**
1. Physical potential at receiver: body potential V_B relative to phone ground
2. Detection: internal conductor (touch-controller/ADC pin) high-impedance sense
3. Measurement: sample V_B, subtract baseline
4. Detector: envelope / magnitude vs threshold
5. Sampling: at ADC rate
6. Noise: body-channel noise, electrode noise
7. Calibration: baseline tracking
8. Reconstruction: |V_sig| > threshold → bit
9. Feature: none needed (OOK)
10. Classification: OOK slicer → bits

## Framing & link layer (target, to be designed)
- Modulation: OOK (primary), OOK on capacitive (secondary)
- Symbol rate: ≤ ODR/2 (magnetic), ≤ ADC rate/2 (capacitive). Practical ~10–50 bps.
- Preamble: alternating 1010... for baseline estimation + symbol timing
- Sync: correlation with known Barker-like sequence
- Payload: length-prefixed bytes
- Error detection: CRC-16/32 per frame
- Error correction: optional repetition or simple block code (low rate)
- ARQ: stop-and-wait or selective repeat (server assists computation only, never relays)
- Duplex: half-duplex (time-division; LRA can't transmit and magnetometer can't... actually magnetometer can sample while LRA drives, but self-interference; use TDD)

## Implementation risks (honest)
1. **LRA arbitrary waveform drive:** OS vibrator API typically offers on/off/amplitude/duration/canned waveforms, NOT arbitrary current synthesis at 135–235 Hz. May reduce to OOK only. UNVERIFIED on real phone.
2. **Magnetometer ODR access:** 100 Hz (AK0991x, common) → <50 bps symbol rate; 400 Hz (BMM350) → <200 bps; 2.5 kHz (AK09940A, rare) → enables AM.
3. **Internal conductor drive/sense:** touch-controller / ADC pins not exposed as arbitrary AC drive/sense via public APIs. Capacitive body may be unimplementable on ordinary phones without root/kernel access.
4. **Body channel variability:** posture, hydration, clothing, contact pressure change sigma, contact area, C_gnd dynamically.
5. **No physical validation yet:** all results are simulation. Real-phone over-the-air test required.

## Classification summary
| Hypothesis | Mechanism | Classification |
|---|---|---|
| HYP-01 | Magnetic NFMI OOK (LRA → magnetometer) | Supported by simulation; REQUIRING PHYSICAL VALIDATION |
| HYP-02 | AM/ASK magnetic at LRA resonance | REJECTED on ordinary phones (carrier aliasing, 100–400 Hz ODR) |
| HYP-03 | Capacitive body coupling (internal conductor → body) | Nominal supported; worst-case fails → INCONCLUSIVE, requiring physical validation |
| HYP-04 | Galvanic body coupling | REJECTED (no exposed electrodes; safety current limit defeats signal) |
| HYP-05 | Hybrid magnetic + capacitive diversity | Supported as systems synthesis; composes HYP-01 + HYP-03 |

## Next steps (physical validation)
1. Confirm LRA arbitrary-waveform drive capability on a real phone (or reduce to OOK).
2. Measure actual LRA coil parameters (N, R, I_max) — proprietary, not public.
3. Confirm magnetometer ODR and baseline-subtraction performance on real phone.
4. Pocket-to-pocket over-the-air test: magnetic (primary) and capacitive (secondary).
5. Measure body-channel variability across clothing/contact/posture.

## Git state
All files committed and pushed to `mission/smartphone-pocket-link` on `https://github.com/saranmatsa/xpock.git`. Working tree clean (except pre-existing `ENGINES` submodule modification and untracked `smartphone-pocket-comm/` scaffold, neither created by this work).

## Citations
- MagneComm+ (IEEE TMC 2023): CPU EMI + magnetometer NFMI, 10 cm/110 bps. [tmc21_xue.pdf]
- MagneComm (MobiCom'17): magnetometer NFMI, 110 bps/10 cm. [mobicom17_pan.pdf]
- Pulse (Ubicomp'14): solenoid + smartphone magnetometer ASK, 44 bps. [ubicomp14c.pdf]
- Automotive PKE 125 kHz LF magnetic + 3-axis magnetometer. [Microchip AN]
- Biot-Savart smartphone magnetometer verification (~0.1 µT). [FizziQ; IOP MST 10.1088/1361-6552/aa83e3]
- Galvanic/capacitive HBC 0.9 kbps–2 Mbps, 4–28 cm. [Zhao 2017 Wiley; Naranjo-Hernández 2018]
- Capacitive through clothing (no direct contact). [Zhao 2017 Table 1]
- Power-over-Skin pocket-through-fabric body coupling. [UIST'24 PowerOverSkin.pdf]
- Human-structure-human EQS, f≤10 MHz. [PMC11836317]
- US9218099B2 touch-panel→body→device D2D. [US9218099B2]
- Body conductivity ~0.28 S/m at 10–100 kHz. [Gabriel et al.; niremf.ifac.cnr.it]
- LRA resonance 135–235 Hz, narrow band. [jonesconsortium.com; Android FOAM docs]
- Magnetometer specs: AK0991x (0.15 µT/LSB, 100 Hz), BMM350 (190 nT, 400 Hz), AK09940A (40 nT, 2.5 kHz). [AKM/Bosch datasheets]
