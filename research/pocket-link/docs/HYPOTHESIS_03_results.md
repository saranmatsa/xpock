# HYPOTHESIS HYP-03 — RESULTS AND CLASSIFICATION

## Mechanism under test
Capacitive body-coupled communication (EQS-HBC), water/ions as medium. Phone A drives an internal conductor (frame/touch-layer/USB-shield) at AC V_tx, coupled to the body through pocket fabric; body (~60% water, ~0.28 S/m at 10–100 kHz) conducts; phone B senses body potential via an internal high-impedance electrode.

## Model executed
`research/pocket-link/models/python/capacitive_body_model.py` — 2x2 nodal analysis (Vtx, Ctx/Crx, R_body=L/(sigma*A_body), body-to-environment caps C_A_gnd/C_B_gnd, RX input Rin||Cin). Channel gain H(f)=Vrx/Vtx. Detectable if |Vrx| > 1 mV conservative (100 uV optimistic). Body current < 0.5 mA safety.

Plus tornado/worst-case: `tornado_hyp03.py` — one-at-a-time extremes + worst/best combinations.

## Reproducible results (representative)

### Baseline (f=500 kHz, L=0.5 m, A_body=0.02 m^2, Vtx=1 V, eps_r=4, cloth 1 mm, area 5 cm^2, Ctx=Crx~13 pF, C_A_gnd=C_B_gnd=100 pF)
- |H| = 0.0623, |Vrx| = 62.3 mV, body current = 26 uA, safe=True, SNR vs 1 mV = 62x
- **Detectable: YES (conservative + optimistic)**

### Frequency sweep (10 kHz → 10 MHz), baseline otherwise
- |Vrx| stays 49.9–62.3 mV across the whole EQS range; body current rises to 498 uA at 10 MHz (still < 500 uA safe)
- Detectable at all frequencies tested

### Tornado one-at-a-time extremes (sorted by Vrx)
| Case | Vrx (uV) | I_body (uA) | safe | detectable @1 mV |
|---|---|---|---|---|
| Vtx_LO_0.1V | 6,230 | 2.6 | yes | yes (SNR 6.2x) |
| cGnd_HI_1nF | 6,762 | 27 | yes | yes (SNR 6.8x) |
| area_SMALL_1cm2 | 7,136 | 5.5 | yes | yes (SNR 7.1x) |
| cloth_THICK_2mm | 26,675 | 13.5 | yes | yes |
| epsR_LO_3 | 44,469 | 19.9 | yes | yes |
| f_LO_10kHz | 49,982 | 0.5 | yes | yes |
| L_LONG_1.0m | 62,276 | 26 | yes | yes |
| A_SMALL_0.01m2_dry | 62,276 | 26 | yes | yes |
| BASELINE | 62,299 | 26 | yes | yes |
| Vtx_HI_5V | 311,494 | 130 | yes | yes |
| cloth_THIN_0.5mm / area_LARGE_10cm2 | 129,397 | 48 | yes | yes |
| cGnd_LO_1pF | 584,790 | 11.6 | yes | yes |
| BEST_COMBINATION | 4,398,195 | 167 | yes | yes |

### WORST-CASE COMBINATION (all adverse simultaneously)
f=10 kHz, L=1.0 m, A_body=0.01 m^2, Vtx=0.1 V, eps_r=3, cloth 2 mm, area 1 cm^2, C_A_gnd=C_B_gnd=1 nF:
- |Vrx| = **5.14 uV**, body current = 0.004 uA, safe=True
- SNR vs 1 mV = 0.005 → **NOT detectable** (fails even optimistic 100 uV threshold)

### Parameter sensitivity ranking (impact on Vrx)
1. Vtx (linear, 0.1→5 V = 50x)
2. Contact area / cloth thickness / eps_r (coupling capacitance Ctx~Crx, ~10x range)
3. Body-to-environment ground capacitance C_gnd (1 pF→1 nF changes return path)
4. Path length L / body area A_body (R_body, modest effect because R_body is small relative to capacitive reactances at 500 kHz)
5. Frequency (weak effect within EQS band)
Body current: never approaches the 0.5 mA safety limit in any case tested — safety is NOT the binding constraint; detection threshold is.

## Classification: INCONCLUSIVE — REQUIRING PHYSICAL VALIDATION

### Why not "supported"
The EQS body-conduction physics is ESTABLISHED (galvanic/capacitive HBC literature; Power-over-Skin UIST'24 pocket-through-fabric coupling; US9218099B2 touch-panel→body→device D2D). The nominal-case simulation shows a large margin (62 mV at 1 mV threshold). HOWEVER:

1. **Worst-case combination fails** (5.14 uV << 1 mV). HYP-03 is NOT robust: it depends on a favorable combination of Vtx, contact area, clothing thickness, path length, and body-ground leakage. Two pocketed phones may easily fall into an adverse combination.
2. **Critical unverified access assumption:** Phone A must drive an internal conductor at arbitrary AC V_tx, and Phone B must sense body potential via a high-impedance input. Public OS APIs do NOT expose touch-controller electrodes or ADC pins as arbitrary AC drive/sense nodes. Without root/kernel access or hardware modification (prohibited: no external attachments), this mechanism may be unimplementable on ordinary smartphones.
3. **Body channel variability:** Posture, hydration, clothing layers, contact pressure, and proximity to other conductive objects change sigma, A_body, C_gnd dynamically — no fixed link budget.

### Supporting evidence (cited)
- Galvanic/capacitive HBC: 0.9 kbps–2 Mbps over 4–28 cm, 10 kHz–1 MHz. [Zhao 2017 Wiley; Naranjo-Hernández 2018]
- Capacitive coupling does NOT require direct skin contact. [Zhao 2017 Table 1]
- Power-over-Skin (UIST'24): 40 MHz RF through pocket fabric + underwear to body-worn receivers. [chrisharrison.net PowerOverSkin.pdf]
- Human-structure-human EQS communication, f <= 10 MHz, non-radiative. [PMC11836317]
- US9218099B2: capacitive touch panel → body → device D2D. [US9218099B2]
- Body conductivity ~0.28 S/m at 10–100 kHz; relative permittivity up to 10^5 low-f. [Gabriel et al. tissue database; niremf.ifac.cnr.it]

### Contradicting / risks
- Coupling through clothing is fF–pF; injected current small.
- No public OS API for arbitrary AC drive/sense on internal phone conductors (key implementation blocker, analogous to HYP-01's LRA API problem).
- No published experiment: two pocketed phones via internal capacitive body coupling.
- Body channel highly variable; safety limits current (not binding in model, but real).

### Next step
HYP-03 remains requiring physical validation AND an implementation-access investigation: (a) can an ordinary phone's internal conductor be driven/sensed at AC without root/hardware mods? (b) pocket-to-pocket over-the-body measurement. Treat positive nominal simulation as a prediction, not demonstrated operation.

## Boundary / sensitivity / failure cases tested (simulation)
- Worst-case combination (all adverse): fails detection
- f -> 10 kHz: capacitive reactance high, but still detectable at nominal Vtx
- f -> 10 MHz: body current nears 500 uA safety (still safe); EQS approximation begins to break
- Vtx -> 0.1 V: barely detectable (6.2 mV)
- Contact area -> 1 cm^2: barely detectable (7.1 mV)
- C_gnd -> 1 nF: body leaks to environment, Vrx drops to 6.8 mV
- Cloth 2 mm + area 1 cm^2: Ctx/Crx ~1.3–2.2 pF, still detectable at nominal Vtx
