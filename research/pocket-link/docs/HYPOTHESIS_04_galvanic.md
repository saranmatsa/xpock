# HYPOTHESIS HYP-04: GALVANIC BODY COUPLING (DIRECT CURRENT INJECTION) — CONSTRAINT EVALUATION

## 1. Falsifiable hypothesis
**HYP-04:** Galvanic (direct-conductive) coupling — injecting an AC current into the user's body through electrodes in direct skin contact, sensed by a second phone — can transfer data between two pocketed phones.

**Null hypothesis H0-04:** Galvanic coupling requires direct skin-contact electrodes; the mission prohibits exposed electrodes/attachments and limits hardware to internal phone components. Through pocket fabric, galvanic contact is impossible, so HYP-04 cannot be realized under the mission constraints.

**Falsification condition:** HYP-04 is rejected if (a) the mission's "no exposed electrodes/attachments" rule precludes the skin-contact electrodes galvanic coupling requires, AND/OR (b) modeling shows that through clothing the galvanic path degenerates into the capacitive path (HYP-03) with no advantage.

## 2. Physical mechanism and assumptions

### Mechanism (galvanic / waveguide HBC)
Galvanic coupling HBC (Handa et al. 1997; Hachisuka et al. 2003; Wegmueller 2005/2007): two TX electrodes in direct skin contact inject an alternating current (1–3 mA, 2–160 kHz) into the body; two RX electrodes on the skin measure the resulting voltage. The body's ionic conductivity (~0.28 S/m) conducts the signal; muscle characterizes near-field, skin characterizes far-field. Demonstrated 0.9 kbps–255 kbps over 4–28 cm with dedicated electrodes.

### Assumptions (and why they fail under mission constraints)
A1. Direct skin-contact electrode pair at TX and RX. **VIOLATED:** mission prohibits exposed electrodes, cameras, screens, speakers, microphones, external devices/attachments. An ordinary phone in a pocket has no exposed skin-contact electrode.
A2. Galvanic current 1–3 mA injected into body. Safety limits apply (perception/stimulation thresholds).
A3. Receiver electrodes on skin measure body potential. **VIOLATED:** same constraint.

### What "internal hardware" could approximate an electrode
Phone chassis / metallic frame / USB cable shield / touch-sense layer — but these are separated from the skin by pocket fabric (+ possibly underwear), i.e., a dielectric layer. That makes the coupling CAPACITIVE, not galvanic. So any attempt at "galvanic" through clothing degenerates to HYP-03 (capacitive body coupling).

## 3. Supporting and contradicting evidence (cited)

Supporting (galvanic HBC works WITH electrodes):
- Handa et al. 1997: ECG signal modulated into µA current, chest electrodes → wrist electrodes, 0.9 kbps, 8 µW. [Zhao 2017 review]
- Hachisuka et al. 2003: 2–160 kHz, 1–3 mA into cadaver leg, 37–47 dB attenuation, 9.6 kbps at 28 cm. [Zhao 2017]
- Wegmueller et al. 2005: 255 kbps, 10–15 cm, BPSK, −3 dBm. [Zhao 2017]
- Wegmueller 2007: 1.23 Mbps peak, 64 kbps, 10–25 cm. [Zhao 2017]
- Galvanic more stable/less environment-influenced than capacitive; lower frequency (10 kHz–1 MHz). [Naranjo-Hernández 2018]

Contradicting / constraints:
- Requires 4 electrodes (2 TX + 2 RX) in direct skin contact. [Naranjo-Hernández 2018 §2.1.2]
- Must comply with EMC regulations; currents below safety limits; 10 kHz–1 MHz to avoid physiological interference. [Naranjo-Hernández 2018]
- Mission prohibits exposed electrodes/attachments; ordinary phone in pocket has no skin contact.

## 4. Mathematical model

Galvanic channel (with electrodes): same nodal model as HYP-03 but C_tx, C_rx replaced by direct contact resistance R_contact (skin-electrode impedance, ~kΩ–MΩ, frequency-dependent) and R_body = L/(sigma*A_body). Channel gain magnitude roughly |H| ~ R_body/(R_contact + R_body) * divider — with good skin contact R_contact << R_body, so most of V_tx drops across R_body and |Vrx| is large.

Through clothing (no electrode): contact becomes a dielectric layer → C_tx = eps0*eps_r*A/d_cloth (pF–tens of pF), exactly HYP-03. The galvanic advantage (low R_contact) disappears.

Model: compute |Vrx| for (a) direct galvanic contact (R_contact = 1 kΩ) vs (b) through-clothing capacitive (C_tx = C_rx = 13 pF, as in HYP-03 baseline) at V_tx = 1 V, f = 500 kHz, L = 0.5 m. Show (a) >> (b) but (a) requires prohibited electrodes, (b) = HYP-03.

## 5. Implementation
`models/python/galvanic_constraint.py` — compare direct-contact galvanic vs through-clothing capacitive |Vrx|; demonstrate galvanic requires skin contact.

## 6. Boundary / sensitivity / failure cases
- R_contact -> infinity (no contact, clothing only): galvanic → capacitive (HYP-03)
- R_contact -> 0 (perfect skin contact): galvanic advantage, but requires electrodes
- Safety: I_body < 0.5 mA limits V_tx for galvanic
- Electrode-skin impedance varies with sweat, pressure, contact area

## 7. Recording
Code, parameters, outputs. Classification: rejected (constraint) / requiring physical validation.

## 8. Conclusion
Pending constraint analysis + model.
