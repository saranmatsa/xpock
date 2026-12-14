# HYPOTHESIS HYP-05: HYBRID MAGNETIC + CAPACITIVE-BODY DIVERSITY

## 1. Falsifiable hypothesis
**HYP-05:** A hybrid system that transmits on BOTH the magnetic NFMI channel (HYP-01, LRA voice coil → magnetometer) and the capacitive body channel (HYP-03, internal conductor → body → internal conductor), with receiver diversity selection or combining, achieves higher link availability across pocket orientations and body-contact states than either mechanism alone, using only internal phone hardware.

**Null hypothesis H0-05:** The two mechanisms fail in correlated conditions (e.g., phones far apart/oriented badly kills magnetic; clothing/contact poor kills capacitive), so hybrid adds no availability; or the implementation complexity / OS-access requirements make hybrid impractical.

**Falsification condition:** If modeling shows the hybrid's worst-case available range is no greater than the better of the two single mechanisms, OR both require unavailable OS hardware access so neither can be implemented, HYP-05 is rejected. If hybrid extends availability beyond max(single mechanisms) across the orientation/contact state space, HYP-05 is supported (pending physical validation).

## 2. Physical mechanism and assumptions

### Mechanism (diversity combining)
- **Channel 1 — Magnetic NFMI (HYP-01 OOK):** Transmitter drives LRA voice coil; receiver magnetometer measures |B|. Works regardless of body contact, depends on 3-axis orientation and separation (1/d^3). Range ~3–7 cm (simulation, nominal coil), robust to body (non-magnetic). Limited by magnetometer ODR (symbol rate < ODR/2) and LRA drive API access.
- **Channel 2 — Capacitive body (HYP-03):** Transmitter drives internal conductor at AC; body conducts; receiver senses body potential. Works when both phones are on the same body with decent clothing contact, depends on contact area, clothing thickness, path length, body-ground leakage. Range up to ~1 m body path (simulation nominal), robust to phone orientation (body conduction is quasi-isotropic), but fails in worst-case clothing/contact combos (tornado worst case 5.14 µV).

### Diversity strategies
- **Selection combining:** receiver picks the channel with higher instantaneous SNR.
- **Maximal ratio combining:** if both channels accessible, combine (not directly possible since they're different physical quantities — B-field vs body voltage — but symbol decisions can be OR'd / voted).
- **Mode selection:** transmitter chooses channel based on link quality feedback.

### Assumptions
A1. Both transmitter channels can be driven simultaneously or time-multiplexed (LRA + internal conductor). Requires hardware access to both (LRA via vibrator API, internal conductor via touch-controller — both uncertain).
A2. Both receiver channels can be sensed simultaneously (magnetometer + body potential sensor). Both uncertain via public APIs.
A3. Failures are at least partially uncorrelated: magnetic fails at large separation/bad orientation; capacitive fails at poor clothing contact/long body path/high body-ground leakage.

## 3. Supporting and contradicting evidence

Supporting:
- Diversity combining is a standard, established technique to improve availability across fading channels. (General communications principle.)
- HYP-01 simulation: magnetic BER=0 at 1–5 cm, marginal at 8 cm (non-resolvable ODR issues for AM, but OOK works).
- HYP-03 simulation: capacitive BER=0 (nominal 62 mV margin) but worst-case 5.14 µV (fails).

Contradicting / risks:
- Both mechanisms require OS hardware access that public APIs generally do not expose (LRA arbitrary drive, internal conductor drive/sense). If either is unavailable, hybrid degrades to the other single mechanism.
- Failure correlation: if phones are far apart (>10 cm), magnetic is weak AND body path is long → both may fail simultaneously (correlated failure at large separation).
- Implementation complexity doubles (two transducers, two receiver chains, diversity logic).

## 4. Mathematical model

No new physics — combines HYP-01 (magnetic B_tx(d), SNR_mag) and HYP-03 (capacitive |H(f)|, SNR_cap). Hybrid available if SNR_mag > threshold OR SNR_cap > threshold (selection combining). Availability = P(SNR_mag > thresh OR SNR_cap > thresh) over the state space (d, orientation, contact, clothing).

Worst-case single mechanism range:
- Magnetic (HYP-01): ~3–7 cm nominal (BMM350/AK0991x), up to ~14 cm with optimistic coil (N=200, R=10 mm).
- Capacitive (HYP-03): up to ~1 m body path nominal, but worst-case combination fails even at short range.

Hybrid worst-case: max(magnetic_range, capacitive_range) at each state; availability = fraction of state space where at least one works.

## 5. Implementation
No new simulation file needed — HYP-05 is a systems synthesis of HYP-01 + HYP-03 results. Documented in this doc + system architecture.

## 6. Boundary / sensitivity / failure cases
- Phones far apart (>10 cm) AND poor clothing contact: both fail (correlated)
- One phone not on a body (e.g., on a table): capacitive fails (no body), magnetic may still work
- Two different people not touching: capacitive needs a shared body path; magnetic works across air
- Magnetic orientation worst-case (equatorial) halves range; capacitive is orientation-insensitive

## 7. Classification: SUPPORTED AS SYSTEMS SYNTHESIS (pending physical validation)

HYP-05 is supported at the architecture level: combining magnetic (orientation-sensitive, body-independent, cm range) and capacitive (orientation-insensitive, body-dependent, up to ~1 m path but clothing-sensitive) extends availability over either alone where their failure modes are uncorrelated. Both remain requiring physical validation and both face the OS-hardware-access risk. Hybrid does not create new physics; it composes HYP-01 + HYP-03.

## 8. System design implication
Use magnetic NFMI (HYP-01 OOK) as the PRIMARY channel (works across air, no body required, orientation handled by 3-axis magnetometer magnitude). Use capacitive body (HYP-03) as a SECONDARY/augmenting channel when both phones are on the same body (extends range, orientation-insensitive). Galvanic (HYP-04) and AM (HYP-02) are excluded.
