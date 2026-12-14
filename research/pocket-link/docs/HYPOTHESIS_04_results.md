# HYPOTHESIS HYP-04 — RESULTS AND CLASSIFICATION

## Mechanism under test
Galvanic body coupling (direct current injection through skin-contact electrodes), compared against through-clothing capacitive coupling (HYP-03), under the mission's safety limit (body current < 0.5 mA) and no-exposed-electrodes constraint.

## Model executed
`research/pocket-link/models/python/galvanic_constraint.py`
- Galvanic: series circuit contact_TX + R_body + contact_RX; V across body = V_tx * R_body/(2*R_contact + R_body)
- Conditions: f=500 kHz, L=0.5 m, A_body=0.02 m^2 (R_body=89.3 Ω), V_tx=1 V
- Capacitive (HYP-03 baseline): C_tx=C_rx=17.7 pF (eps_r=4, 1 mm cloth, 5 cm^2), nodal model, Vrx=62.3 mV

## Reproducible results

### Galvanic direct skin contact vs contact resistance
| R_contact (Ω) | Vrx (µV) | body current (µA) | safe (<0.5 mA)? | detectable @1 mV? |
|---|---|---|---|---|
| 100 (good contact) | 308,642 | 3,456 | NO | no (unsafe) |
| 1,000 | 42,735 | ~346 | borderline | yes (if safe) |
| 10,000 | ~4,460 | ~35 | yes | yes |
| 100,000 | 446 | 5.0 | yes | NO |
| 1,000,000 | 44.6 | 0.5 | yes | NO |

### Capacitive through clothing (HYP-03 baseline, for comparison)
- Vrx = 62,299 µV = 62.3 mV, body current = 26 µA, safe = yes, detectable = yes

## Classification: REJECTED under mission constraints

### Reasons
1. **No exposed electrodes allowed:** Galvanic requires 4 skin-contact electrodes (2 TX, 2 RX) in direct skin contact. Mission prohibits exposed electrodes/attachments; ordinary phone in pocket has none. Through clothing there is NO galvanic contact — only a dielectric layer.
2. **Safety current limit defeats galvanic signal:** To get a strong galvanic signal you need low contact resistance (good skin contact), but that drives real current through the body. At R_contact=100 Ω, body current = 3.46 mA >> 0.5 mA safety limit. To stay under 0.5 mA, R_contact must be ~1 MΩ, which drops Vrx to 44.6 µV — undetectable.
3. **Capacitive outperforms galvanic under safety:** HYP-03 capacitive gives 62.3 mV at only 26 µA body current — safe and detectable. Capacitive coupling uses displacement current (no net charge through body), so it avoids the galvanic safety constraint while still coupling AC voltage.

### Key physical insight
Through pocket fabric, galvanic coupling is impossible (no contact). Any "galvanic-like" attempt through clothing degenerates to capacitive (HYP-03). Capacitive is the viable body-mediated path; galvanic is not.

## Supporting evidence (cited)
- Galvanic HBC requires direct skin-contact electrode pairs, 1–3 mA current, 10 kHz–1 MHz, EMC/safety compliance. [Zhao 2017 Wiley; Naranjo-Hernández 2018 §2.1.2]
- Capacitive coupling does NOT require direct skin contact. [Zhao 2017 Table 1]

## Contradicting / risks
- Real skin-electrode contact resistance is highly variable (sweat, pressure, area); 100 Ω–1 MΩ range is realistic.
- Safety limit (0.5 mA) is conservative; perception threshold ~1 mA, but stimulation risk exists. Even at 1 mA, galvanic Vrx at safe current is marginal.

## Next step
HYP-04 rejected. Do not build on galvanic. The viable body-mediated mechanism is HYP-03 capacitive (nominal supported, worst-case fails — inconclusive/requiring physical validation).
