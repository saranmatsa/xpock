# XPOCK Master Optical Communication Experiment

**Protocol version:** 1.0  
**Evidence class:** computational experiment only; no physical optical apparatus is operated by this code.

## Objective

Determine which tested XPOCK-generated polarization/topology configuration carries a four-symbol message most reliably through the modeled free-space optical channel, under a fixed launched-photon budget and a receiver that estimates polarization from photon counts. Do not presuppose that skyrmion-number modulation (SKM) is superior.

The experiment uses four reference configurations:

1. **OAM_LG:** canonical XPOCK Laguerre–Gaussian modes with four azimuthal indices.
2. **OAM_matched:** an azimuthal-mode control built on the SKM candidate's scalar envelope/phase/apodization/coherence profile.
3. **Intensity modulation:** four power levels, with a pilot consuming part of the same total photon budget so that the receiver can estimate channel gain.
4. **4-PPM:** one pulse in one of four time slots, detected with photon time tags and slot jitter.

All methods encode two bits per symbol. OAM_matched, intensity and PPM use the same scalar profile as the SKM candidate they accompany; OAM_matched adds an azimuthal index, intensity changes the power level, and PPM changes the time slot. OAM_LG is an independent canonical OAM reference generated with XPOCK's Laguerre-Gaussian node. These are not exhaustive optimization campaigns for every baseline. This is a per-symbol comparison; it is not a claim of equal symbol rate, bandwidth, hardware cost, or joules per second. A separate throughput/energy experiment is needed for those comparisons.

## Hypotheses to falsify

- **H1 — SKM recoverability:** a receiver can recover the transmitted topological charge from noisy Stokes measurements after propagation, without access to the transmitted complex field.
- **H2 — configuration dependence:** beam envelope, phase front, apodization, source coherence and global polarization-basis rotation materially affect the recoverability of SKM.
- **H3 — comparative advantage:** at least one SKM configuration has lower symbol error or higher mutual information than canonical/matched OAM, intensity and 4-PPM at matched average launched photons and matched channel realizations.
- **H4 — model dependence:** SKM's apparent advantage changes when amplitude scintillation is enabled rather than testing only phase screens.
- **H5 — numerical robustness:** any apparent advantage survives grid refinement and independent validation seeds.

H3 is not required to pass. A result in which intensity or PPM wins is a valid scientific outcome.

## Fixed candidate space: 648 SKM configurations

The code enumerates the Cartesian product of six pre-registered factors:

| Factor | Values | What it probes |
|---|---|---|
| XPOCK spatial mode | Gaussian, HG(1,0), LG(0,1), super-Gaussian | Beam envelope and spatial-mode nodes |
| Additional phase front | Flat, x-tilt, defocus | Phase structure interacting with propagation |
| Amplitude apodization | None, raised-cosine edge taper | Edge diffraction and finite support |
| Spatial coherence | Coherent, Gaussian-Schell short, Gaussian-Schell long | Coherence length at 0.25 or 0.75 beam waists |
| Global polarization rotation | 0°, 22.5°, 45° | Sensitivity to a change of polarization-analysis basis |
| Topological texture radius | 0.75, 1.00, 1.25 × nominal radius | How spatial extent of the skyrmion changes robustness and measurement resolution |

This gives 4 × 3 × 2 × 3 × 3 × 3 = **648** candidate configurations. The encoded topological charge alphabet remains `(-2, -1, +1, +2)` so every configuration carries the same two bits per symbol.

SKM source fields are generated with XPOCK's `SpatialMode` and `PolarizationTexture` classes. A scalar spatial envelope and phase front multiply both Jones components. A common real Jones rotation is applied after the texture. Each realization is normalized to unit integrated launch energy before the photon budget is applied.

### Coherence handling

The existing XPOCK `CoherenceModel` returns an averaged intensity field, which is not sufficient to reconstruct the cross-polarization terms required for Stokes measurements. The master experiment therefore represents partial coherence as an ensemble of complex Gaussian-Schell source realizations, propagates each realization, averages the six analyzer intensities (not the complex fields), and then samples detector counts. The random source field is normalized per realization to keep launch energy fixed. This is an explicit source-model assumption, not a measured laser coherence function.

### Why temporal pulse shapes are not a screening factor yet

The current XPOCK turbulence solver propagates a narrowband 2-D spatial field at one wavelength; it does not propagate a broadband `(x,y,t)` field through a dispersive channel. Applying a temporal envelope to both Jones components would therefore be a common scalar factor and would not create a meaningful temporal-shape comparison in this solver. 4-PPM is included as a timing reference. A later temporal experiment should first add and validate a time/frequency-resolved propagation model before ranking Gaussian, sech, chirped or other pulse profiles.

## Experimental stages

### Stage 0 — numerical and receiver gates

The test suite checks:

- the 648 candidate IDs are unique;
- the H/V, D/A and R/L analyzer equations reproduce XPOCK's Stokes sign convention;
- the lattice solid-angle estimator agrees with XPOCK's skyrmion-charge estimator on ideal known textures;
- ideal charges `-2, -1, +1, +2` remain integer-valued under the tested source grid refinements;
- the Gaussian-Schell generator is reproducible for a fixed seed;
- the generated Jones field has unit integrated launch energy;
- the mutual-information and Wilson confidence-interval calculations behave as expected.

### Stage 1 — broad screening

All candidate configurations are tested at the configured screening operating point (default: 100 m, `Cn²=10⁻¹³ m⁻²ᐟ³`, 10⁵ launched photons per symbol). Symbol states are balanced. A fresh turbulence realization is generated for each independent trial, and **the exact same phase and amplitude screen arrays are reused across all candidate configurations within that trial**.

Screening is exploratory. Candidates are ranked conservatively by the lower 95% Wilson bound on symbol-success probability, then empirical mutual information, then valid-pixel coverage. The held-out shortlist prefers distinct spatial/phase/apodization/coherence profiles rather than spending every validation slot on global polarization rotations of the same scalar beam. The full screening table is preserved; no candidate is silently discarded from the report. The report also exports all 15 two-factor interaction maps so that promising combinations are visible rather than relying only on one-factor averages.

### Stage 2 — held-out selection validation

Only the configured shortlist (default: three candidates) proceeds. Validation uses a different deterministic seed range from screening. Each held-out trial draws one channel realization and reuses it for the selected SKM candidates and the OAM, intensity and PPM controls. Stage 2 ranks candidates by mean fixed-decoder SER, then worst-condition SER, then mean held-out mutual information. This makes exact symbol recovery the primary objective while retaining MI as a complementary channel-capacity measure.

The default validation matrix varies:

- distances: 100 m and 500 m;
- `Cn²`: 0, 10⁻¹⁴, 10⁻¹² and 10⁻¹¹ m⁻²ᐟ³;
- turbulence model: phase-only and phase-plus-amplitude scintillation;
- launched photons per symbol: 10³, 10⁴, 10⁵ and 10⁶;
- balanced four-symbol input sequence;
- stage-2 validation trials per symbol state (15 by default).

### Stage 3 — independent confirmation

The single stage-2 winner is re-run against all references across the same condition matrix, but with a separate seed range offset from both screening and selection validation. The default confirmation count is 30 independent trials per symbol state. This is a one-time confirmatory repeat: stage 3 does not choose a replacement winner. A candidate that looks strong in stage 2 but fails to reproduce in stage 3 must be reported as not independently confirmed. Stage-3 confidence intervals remain pointwise and do not correct for all comparisons across conditions.

The report records the Rytov variance computed by the XPOCK channel model for each distance/`Cn²` combination. It is a model-derived regime indicator, not a measured atmospheric profile.

### Receiver models (used in stages 2 and 3)

#### SKM polarimeter

The receiver does **not** read the transmitted or received complex Jones arrays to recover the message. It forms six analyzer intensities:

- H/V: `|Ex|²`, `|Ey|²`;
- D/A: `|Ex ± Ey|² / 2`;
- R/L: `|Ex ± i Ey|² / 2`, with the sign chosen to match XPOCK's `S3 = 2 Im(Ex conj(Ey)) / S0` convention.

The complete received photon budget is divided equally among the three analyzer bases. Each detector pixel is sampled with Poisson shot noise, per-pixel dark counts and Gaussian read noise. The Stokes map is reconstructed from those six count images; its lattice solid angle estimates `Q`. Pixels with insufficient counts or low estimated Stokes-vector magnitude are excluded from the integration mask. If too little of the skyrmion disk is measurable, the symbol is recorded as an erasure rather than forcing a decode.

The 0.85 minimum valid-pixel fraction, 2-count threshold, 0.5 Stokes-length threshold, 1-electron read noise and 0.01 expected dark counts per polarimeter pixel per analyzer exposure are declared simulation settings. Scalar OAM, intensity and PPM receiver outputs separately use 0.01 expected dark counts per output channel/slot per symbol. These are not specifications for a particular camera or detector and should be swept when hardware is selected.

#### OAM receiver

OAM transmit and receive bases are constructed from XPOCK Laguerre–Gaussian modes and orthonormalized numerically on the finite grid/aperture. The receiver uses an idealized mode sorter with shot noise, dark counts and read noise. It is an optimistic reference receiver; real mode sorters have loss, crosstalk and alignment constraints not represented here.

#### Intensity receiver

Four intensity levels `(0.4, 0.8, 1.2, 1.6)` have mean 1.0. Ten percent of the total photon budget is reserved for a pilot used to estimate channel gain. The remaining photons carry data. This is a pilot-calibrated bucket detector model; it is not a complete hardware design.

#### 4-PPM receiver

The four PPM slots carry two bits per symbol. Received photons are Poisson sampled and assigned to slots using a configurable Gaussian timing-jitter model. Dark counts and read noise are included. Clock recovery, guard-time design and pulse-shape dispersion are idealized.

### Numerical grid convergence

For each shortlisted SKM candidate and each charge, source charge is recomputed at the configured grid sizes (default 48, 64, 96 and 128). The convergence diagnostic uses a coherent reference realization to isolate discretization from the random speckle realization of partially coherent sources; those stochastic source realizations are assessed separately in the photon-count validation. The masked lattice receiver estimator and XPOCK's existing full-grid estimator are both recorded. Zero-intensity pixels have no defined polarization direction; disagreement between the masked and full-grid estimators is therefore reported, not concealed.

Grid convergence here checks the source texture calculation. It does **not** prove the full optical receiver converges to a physical instrument. The held-out photon-count validation remains a separate test.

## Metrics and selection

Per candidate and per condition, the result includes:

- bit error rate (BER) and symbol error rate (SER);
- Wilson 95% intervals for BER and SER (the bit-wise BER interval treats bits within a symbol as independent and can be optimistic; the symbol-wise SER interval is the primary independent-trial interval);
- empirical mutual information in bits per symbol and an input-stratified parametric-bootstrap 95% interval;
- paired SKM-minus-reference differences in SER and mutual information, with bootstrap 95% intervals that preserve the same symbol and channel trial;
- confusion matrix, erasure count and trial count;
- measured SKM charge mean/standard deviation;
- fraction of texture pixels meeting the receiver count/DOP criteria;
- mean detected photons and Rytov variance.

Stage 2 selects by mean fixed-decoder SER across the configured validation matrix, then worst-condition SER and mean mutual information. The separate stage-3 method ranking uses the same fixed-decoder SER-first rule. Stage 3 independently repeats the selected candidate; it does not replace the selection. Mutual information is invariant to a consistent permutation of output labels, so inspect the fixed-label BER/SER and confusion matrices as well as MI. Inspect condition-level rows before making a claim: an average can hide a failure regime. The top candidate is only the winner among the tested candidates and settings.

## Reproducibility

All source, channel and detector random generators receive deterministic child streams from NumPy `SeedSequence`, separated by stage, condition, trial, candidate and receiver. Candidate screening reuses exactly the same phase/amplitude screens for all configurations in a paired trial; each receiver gets a distinct deterministic noise stream. Screening, selection-validation and confirmation therefore remain independent even when trial counts are increased. The master seed and configuration are recorded in the JSON output. Each trial uses newly generated turbulence screens; all schemes see the same realization within a trial.

Run a short orchestration smoke test:

```bash
python examples/run_master_experiment.py --quick
```

Scale a pilot without editing code, for example:

```bash
python examples/run_master_experiment.py --candidate-limit 72 --top-k 3 --screening-trials-per-state 16 --validation-trials-per-state 100 --seed 20261213
```

Run the full configured experiment:

```bash
python examples/run_master_experiment.py
```

The full default run evaluates 648 candidates and can be computationally expensive. Increase `screening_trials_per_state`, `validation_trials_per_state`, `confirmation_trials_per_state` and `coherence_realizations` for stronger statistical power after the runner has been smoke-tested. Do not interpret a small quick run as evidence of superiority.

Outputs are written to `xpock_output/master_experiment/` by default:

- `MASTER_EXPERIMENT_REPORT.md` — readable summary and limitations;
- `master_experiment.json` — complete configuration and structured results;
- `screening.csv` — all screened candidates;
- `validation.csv` — condition-level shortlist and baseline results;
- `paired_comparisons.csv` — stage-2 paired differences and confidence intervals for SKM against every reference;
- `confirmation.csv` and `confirmation_paired_comparisons.csv` — independent stage-3 repeat of the selected candidate;
- `method_ranking.csv` — overall stage-3 ranking across SKM and the four references, prioritizing fixed-decoder SER;
- `grid_convergence.csv` — source-charge grid refinement;
- `validation_ber.png` — BER versus photon budget.

## What this experiment cannot establish

This is not physical validation. The current channel applies a common scalar phase/amplitude screen to both polarization components and does not model polarization-dependent turbulence, birefringence, depolarization, pointing jitter, realistic transmitter/receiver optics, pixel calibration, detector saturation, or dynamic turbulence during sequential analyzer exposures. The phase-screen spectrum, inner/outer scales and amplitude-screen ratio are inherited from the current XPOCK model and require independent validation against literature benchmarks and measurements. The receiver's aperture and detector parameters are assumed. Temporal pulse propagation is not modeled. Both OAM sorters and the PPM timing receiver are idealizations.

A physical SKM claim requires, at minimum, a calibrated vector-beam transmitter, known launched polarization texture, measured channel/aperture, six calibrated analyzer measurements (or a validated simultaneous Stokes receiver), detector calibration, alignment and pointing characterization, and blind independent symbol trials. The simulation report is a tool for choosing a configuration to test; it is not evidence that the physical link works.
