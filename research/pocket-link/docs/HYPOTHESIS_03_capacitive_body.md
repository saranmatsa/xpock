# HYPOTHESIS HYP-03: CAPACITIVE BODY COUPLING THROUGH CLOTHING (WATER/IONS AS MEDIUM)

## 1. Falsifiable hypothesis
**HYP-03:** A smartphone's chassis / touch-sense electrode, capacitively coupled to the user's body through pocket fabric, can inject an AC signal into the conductive body (~60% water, ~0.28 S/m at 10–100 kHz); a second pocketed phone's chassis senses the resulting body potential, enabling data transfer between two phones without radios, screens, speakers, microphones, cameras, or exposed electrodes.

**Null hypothesis H0-03:** The capacitive coupling through clothing is too weak (fF–pF), the body channel too lossy, and the sense electronics insufficiently sensitive, so the received potential at the second phone falls below detectable levels at any pocket-relevant separation.

**Falsification condition:** If the modeled received voltage |V_rx| at the maximum pocket separation (body path length L ~ 0.3–1 m, e.g., left pocket to right pocket, or two people touching) is below the minimum detectable voltage for ALL permissible transmit voltages, coupling capacitances, frequencies, and body resistances, HYP-03 is rejected. If |V_rx| exceeds a defensible detection threshold, HYP-03 is supported (pending physical validation).

## 2. Physical mechanism and assumptions

### Mechanism (electro-quasistatic body-coupled communication, EQS-HBC)
The human body is ~60% water with dissolved ions (Na+, K+, Cl-), giving bulk conductivity sigma ~ 0.28 S/m at 10–100 kHz and relative permittivity up to 10^5 at low frequency (beta-dispersion). Below ~1 MHz the EQS approximation holds: radiation is negligible, the body behaves as a lossy conductor, and quasi-static electric fields penetrate it.

- **Transmitter (Phone A):** A signal electrode on the phone (touch-controller sensing layer, metallic frame, or USB-cable shield — all internal, none prohibited) is driven at AC voltage V_tx at frequency f (EQS regime, 10 kHz–10 MHz). Through pocket fabric it capacitively couples to the body (coupling capacitance C_tx). Current I_tx flows into the body.
- **Propagation:** The ionic body conducts the signal between the TX and RX coupling points. Body path modeled as resistance R_body = L / (sigma * A_body), where L = separation between coupling points and A_body = effective conducting cross-section. Part of the current returns to environment/ground via body capacitance C_gnd (feet, air).
- **Receiver (Phone B):** A sensing electrode on the second phone capacitively couples to the body (C_rx) and measures the local body potential V_B relative to its own ground, through a high-impedance input (R_in ~ MΩ, C_in ~ pF).

This is capacitive-coupling HBC (no direct galvanic contact; works through clothing). Directly analogous to Power-over-Skin (UIST'24), which showed pocket-transmitted RF power couples through fabric+underwear to the body, and US9218099B2 (capacitive touch panel → body → device D2D).

### Assumptions
A1. Phone A has an accessible internal conductor (frame/touch layer/USB shield) that can be driven at AC V_tx and coupled to the body through clothing. (No exposed electrode; coupling via existing phone metal and touch-sense circuitry.)
A2. Phone B has an accessible internal conductor that can sense body potential via a high-impedance input. (Touch controller / ADC pin repurposed as a sensor — OS access uncertain, a key risk.)
A3. Clothing between phone and body is a thin dielectric (fabric thickness d_cloth ~ 0.5–2 mm, epsilon_r ~ 3–5). Coupling capacitance C = epsilon_0 * epsilon_r * A / d_cloth.
A4. Body is a homogeneous lossy conductor with sigma = 0.28 S/m (10–100 kHz, Gabriel et al.); path length L and cross-section A_body are swept.
A5. EQS regime (f <= 10 MHz): no radiation, body is magnetically/electrically quasi-static.
A6. Return path: body-to-environment capacitance C_gnd (floating ground through feet/air), swept pF–nF.
A7. Transmit voltage V_tx limited by phone rail and safety (swept 0.1–5 V; body current kept below sensory/stimulation thresholds).

## 3. Supporting and contradicting evidence (cited)

Supporting:
- Galvanic coupling HBC: 0.9 kbps–2 Mbps over 4–28 cm with dedicated electrodes, 10 kHz–1 MHz. [Zhao 2017 review, Wiley; Naranjo-Hernández 2018]
- Capacitive coupling HBC works without direct skin contact. [Zhao 2017; Naranjo-Hernández 2018 Table 1: capacitive does NOT require direct body contact]
- Power-over-Skin (UIST'24, Kong et al.): 40 MHz RF coupled to body through clothing; pocket TX (one layer pocket fabric + one layer underwear) delivers usable power to body-worn receivers. Shows body-as-conductor through clothing is real. [chrisharrison.net/projects/poweroverskin/PowerOverSkin.pdf]
- Human-structure-human EQS communication (PMC 2025): capacitive body coupling through touch, EQS regime f <= 10 MHz, non-radiative, energy-efficient. [pmc.ncbi.nlm.nih.gov/articles/PMC11836317]
- US9218099B2 patent: capacitive touch panel of smartphone → human body → another device, D2D communication via body. [US9218099B2]
- Body conductivity: whole body ~0.28 S/m at 10–100 kHz; arm ~0.24 S/m; Gabriel et al. 1996/2006 tissue database. [niremf.ifac.cnr.it/docs/DIELECTRIC/AppendixD.html; iopscience 10.1088/1361-6560/ac9a1e]
- Body relative permittivity up to 10^5 at low frequency (beta-dispersion), enhancing capacitive coupling at low f. [biomedengsci.com; iopscience 10.1088/1361-6560/ac7b64]

Contradicting / risks:
- Coupling through clothing is capacitive (fF–pF), so injected current is small; at low f the capacitive reactance 1/(w*C) is large, attenuating the signal.
- Body channel is lossy and highly variable with posture, hydration, clothing, contact pressure; no fixed link budget.
- Phone touch controllers / ADC pins are not generally exposed as arbitrary AC drive/sense nodes via public OS APIs — implementation access is the key risk (analogous to HYP-01's LRA API problem).
- No published experiment: two pocketed phones via internal chassis capacitive body coupling. Closest prior art uses dedicated electrodes or power (not data) coupling.
- Safety: injecting current into the body must stay below perception/stimulation thresholds (~0.5–1 mA contact, frequency-dependent).

## 4. Mathematical model

Nodal-analysis equivalent circuit (quasi-static, per frequency f):

Nodes: A = body potential at TX coupling point; B = body potential at RX coupling point.
- V_tx --(C_tx)-- node A
- node A --(R_body)-- node B   [R_body = L / (sigma * A_body)]
- node A --(C_A_gnd)-- ground  [body-to-environment at TX]
- node B --(C_B_gnd)-- ground  [body-to-environment at RX]
- node B --(C_rx)-- V_rx_node, with V_rx_node loaded by RX input Z_rx = R_in || C_in

KCL (complex, angular frequency w = 2*pi*f):
  (V_A - V_tx)*j*w*C_tx + (V_A - V_B)/R_body + V_A*j*w*C_A_gnd = 0
  (V_B - V_A)/R_body + V_B*j*w*C_B_gnd + (V_B - V_rx)*j*w*C_rx = 0
  V_rx = V_B * Z_rx / (1/(j*w*C_rx) + Z_rx)

Solve the 2x2 linear system for V_A, V_B, then V_rx. Channel gain H(f) = V_rx / V_tx.

Detectable if |V_rx| > V_min (minimum detectable voltage). V_min swept (1 mV conservative ADC/touch-sense; 100 uV optimistic).

Safety check: body current I_body = |V_A - V_B| / R_body; require I_body < I_safe (e.g., 0.5 mA).

Parameters (swept, not hardcoded to force success):
- sigma: 0.28 S/m (body, 10–100 kHz)
- L: 0.3–1.0 m (pocket-to-pocket on one body, or two touching people)
- A_body: 0.01–0.05 m^2 (effective conducting cross-section)
- C_tx, C_rx: from epsilon_r=3–5, d_cloth=0.5–2 mm, A=1–10 cm^2 → ~10–100 pF
- C_A_gnd, C_B_gnd: 1 pF–1 nF (floating body-to-environment)
- f: 10 kHz–10 MHz (EQS)
- V_tx: 0.1–5 V
- R_in: 1 MΩ, C_in: 5 pF
- V_min: 1 mV (conservative), 100 uV (optimistic)
- I_safe: 0.5 mA

## 5. Implementation
Model in `models/python/capacitive_body_model.py`. Sweep f, L, C_tx/C_rx, V_tx; compute |H(f)|, |V_rx|, body current; determine detectable parameter region; compare to safety limit; report max detectable range and required V_tx.

## 6. Boundary / sensitivity / failure cases
- f -> 0: capacitive reactance -> infinity, signal -> 0 (DC blocked)
- f high (MHz): radiation no longer negligible, EQS breaks; permittivity drops (beta/gamma dispersion)
- C_tx/C_rx -> 0 (thick clothing, no contact): no coupling
- L large: R_body large, attenuation
- A_body small (dry skin, poor contact): R_body large
- V_tx high: body current may exceed safety
- Direct skin contact vs through-clothing: contact changes C by ~100x
- One body (two pockets) vs two bodies (touching): different return paths

## 7. Recording
Code, parameters, seeds, outputs, reproducible results logged per run. Classification: supported / rejected / inconclusive / requiring physical validation.

## 8. Conclusion
Pending model execution.
