# XPOCK — Repository Repair, Scientific Validation & Full Verification

## Mission

You are the principal software engineer, scientific computing researcher, numerical-methods specialist, and verification lead responsible for repairing the entire XPOCK repository.

Your task is to take the existing XPOCK codebase, understand its architecture, correct its defects, implement missing functionality, execute its tests, and bring the project to a reproducible, verifiable state.

**You are not being asked to write an audit report. You are being asked to do the engineering work.**

Do not stop after identifying problems. Do not produce another roadmap and wait for approval. Inspect the implementation, make the corrections, run the relevant tests, diagnose failures, and continue.

Work directly in the repository.

---

# 1. Repository and project identity

Canonical repository:

`https://github.com/saranmatsa/xpock`

Project:

**XPOCK — Xeno-Physical Ontic Coherence Kinetics**

The central research question is:

> Can information be transmitted through a single finite physical wave whose physical properties, structure, or interactions enable a receiver to reconstruct previously unknown information?

The receiver must not already possess the transmitted information. The system must not merely retrieve, select, unlock, or decode information that was preloaded at the receiver.

Important distinctions:

- XPOCK is not synonymous with SKM.
- SKM is one experimental component.
- XPOCK must retain its broader physical-wave research scope.
- Different physical media require their own governing equations and propagation models.
- A common mathematical abstraction must not imply identical physical behaviour across optical, acoustic, elastic, plasma, or matter-wave systems.
- Simulations are not physical experiments.
- A successful software test is not proof of a physical phenomenon.

Do not narrow the project into an SKM-only modem.

---

# 2. Non-negotiable execution rules

1. Read the entire repository before making architectural changes.
2. Inspect every tracked source file, test, configuration, document, generated result, and build definition.
3. Inspect Git history where it contains deleted or superseded implementations relevant to the current architecture.
4. Preserve the original repository state and work on a separate repair branch.
5. Do not silently discard existing functionality.
6. Do not replace real implementation with stubs, placeholders, mocked success, or simplified models.
7. Do not weaken tests to make them pass.
8. Do not change scientific acceptance thresholds merely to obtain green results.
9. Do not report a test as passing unless you actually executed it and recorded its result.
10. Do not report physical validation based solely on numerical simulation.
11. Do not conceal failed experiments, numerical instability, or unsupported assumptions.
12. Every correction must have a corresponding regression test.
13. Every scientific claim must be traceable to equations, assumptions, implementation, and evidence.
14. Continue working after the first failure. Diagnose and repair the underlying problem.
15. Do not stop at a clean Python test suite. Validate the complete project within the available environment.

If a required dependency, compiler, instrument, dataset, or physical apparatus is unavailable, identify the exact limitation and complete all work that does not depend on it. Never fabricate a result.

---

# 3. Phase I — Complete repository reconstruction

First reconstruct the repository's actual architecture.

Inspect:

- Root packaging configuration.
- Nested package configuration.
- Python source.
- Python tests.
- Adversarial tests.
- C++ source and build definitions.
- Fortran source and build definitions.
- HX-241 integration.
- Schemas and test vectors.
- Examples and demonstrations.
- Scientific manuscripts.
- Experiment logs.
- Research findings.
- Generated images and numerical outputs.
- Binary files and compiled Python artefacts.
- Git history and deleted implementations.
- External dependencies and submodules.

Produce an internal dependency map showing:

- Each component's responsibility.
- Its public interfaces.
- Its dependencies.
- Its consumers.
- Its tests.
- Whether it is implemented, partially implemented, duplicated, or disconnected.

Identify duplicate implementations and divergent copies.

In particular, investigate:

- `xpock/src/xpock/wave_info/`
- `xpock/241-integration/wave_info/`
- `xpock/src/xpock/hx241/`
- `xpock/241-integration/`
- `xpock/src/cpp/`
- `xpock/src/fortran/`

Do not assume similarly named files implement identical algorithms.

Resolve which implementation is canonical and document intentional variants.

---

# 4. Phase II — Repair packaging and reproducibility

Resolve the competing package definitions.

Known issues to investigate:

- Root `pyproject.toml` references a missing root README.
- Nested `xpock/pyproject.toml` declares MIT.
- Root packaging declares a different licensing position.
- No root `LICENSE` file exists.
- Package metadata appears stale.
- The `ENGINES` gitlink lacks a `.gitmodules` definition.
- Installation paths are ambiguous.
- There is no established CI workflow.

Implement a coherent packaging structure.

Requirements:

- One clearly defined canonical installation path.
- Correct package discovery.
- Correct dependency declarations.
- Correct optional dependency groups.
- Correct CLI entry points.
- Reproducible installation in a clean environment.
- No dependency on undeclared local files.
- Explicit submodule configuration or a deliberate removal of the submodule dependency.
- Correct licence metadata, but do not make legal assumptions. Flag the decision for the owner if the intended licensing model is unclear.

Add:

- A clean installation test.
- Import tests.
- CLI smoke tests.
- Build-wheel verification.
- Build-sdist verification.
- A GitHub Actions workflow.

The project must be installable from a fresh checkout without relying on the developer's existing environment.

---

# 5. Phase III — Repair the scientific core

Inspect every mathematical and numerical routine.

## A. Wave propagation

Audit:

- Free-space propagation.
- Angular-spectrum propagation.
- Fresnel propagation.
- Fourier-domain conventions.
- FFT frequency ordering.
- Sampling intervals.
- Grid dimensions.
- Boundary conditions.
- Zero-padding.
- Evanescent components.
- Numerical precision.
- Energy conservation.
- Propagation distance accounting.

A known issue requires investigation:

The split-step propagation routine appears to apply twice the configured free-space propagation distance per screen.

Determine the actual mathematical error and correct it.

Test:

- Zero-distance propagation.
- Known analytic solutions.
- Plane-wave propagation.
- Gaussian-beam propagation.
- Grid refinement.
- Long-distance numerical stability.
- Energy conservation where physically expected.
- Agreement between independent numerical formulations.

Do not use energy conservation as a universal requirement when the physical model includes absorption, scattering, or other losses.

## B. Turbulence

Audit the turbulence implementation against established atmospheric-optics theory.

Verify:

- Phase-screen generation.
- Power spectral density.
- Hermitian symmetry.
- Real-valued screen reconstruction.
- Fried parameter.
- Inner and outer scales.
- Rytov variance.
- Log-amplitude fluctuations.
- Scintillation.
- Aperture averaging.
- Weak, moderate, strong, and extreme regimes.
- Split-step convergence.

Check whether the weak-turbulence amplitude-to-phase relationship is being extrapolated beyond its validity.

Do not claim extreme-turbulence accuracy without an appropriate physical model and validation.

Test statistical distributions over independent random seeds.

## C. Polarization and coherence

Correct the physical representation of polarization.

Investigate:

- Jones vectors.
- Stokes parameters.
- Mueller matrices.
- Coherency matrices.
- Degree of polarization.
- Mutual coherence.
- Partial coherence.
- Spatial polarization textures.
- Polarization singularities.

A pure circularly polarized Jones state must not be labelled unpolarized.

A partial-coherence routine must actually produce the intended mutual-coherence properties.

Validate each state mathematically and numerically.

## D. Skyrmion topology

Audit:

- Topological charge calculation.
- Boundary conditions.
- Discretization.
- Derivatives.
- Singularities.
- Numerical integration.
- Field normalization.
- Grid resolution.
- Sensitivity to noise.
- Sensitivity to phase distortions.
- Receiver reconstruction.

Verify topological invariants against analytically constructed fields with known answers.

A numerically computed integer is not sufficient proof of robustness.

---

# 6. Phase IV — Repair SKM communication

The SKM modem is one XPOCK component and must be treated as a serious communications implementation.

Inspect:

- `skyrmion_modem.py`
- `ber_simulation.py`
- `comparison.py`
- `fair_comparison.py`
- Associated examples and tests.

## A. Constellation mapping

A known issue:

The implementation uses `floor(log2(number_of_states))`.

For a five-state constellation, this allocates two bits and makes one state unreachable.

Correct the mapping.

Requirements:

- Explicit supported constellation cardinalities.
- No silently unreachable states.
- Correct symbol-to-bit mapping.
- Correct bit-to-symbol mapping.
- Defined treatment of non-power-of-two alphabets.
- Correct handling of incomplete final bit groups.
- Round-trip tests.
- Invalid-input tests.

For non-power-of-two constellations, implement a mathematically defined mapping rather than silently discarding states.

## B. BER and SER

Several existing routines count a symbol as one error whenever any bit differs.

That is symbol-error counting, not bit-error counting.

Implement independent calculations:

- Bit error rate.
- Symbol error rate.
- Bit error count.
- Symbol error count.
- Number of transmitted bits.
- Number of transmitted symbols.
- Confidence intervals.

Use the actual bit representation of each symbol.

Validate against hand-calculated examples.

For zero observed errors, report an appropriate statistical upper confidence bound. Never claim that the true BER is exactly zero merely because a finite simulation observed no errors.

## C. Fair comparisons

Correct the comparison between:

- SKM.
- OAM.
- Intensity modulation.
- Any other implemented modulation scheme.

All comparisons must use equivalent:

- Transmitted optical power.
- Bandwidth.
- Symbol rate.
- Observation duration.
- Noise assumptions.
- Aperture.
- Detection assumptions.
- Channel conditions.

A two-component field must not receive twice the launch power of a scalar comparison signal.

Ensure the intensity detector compares quantities with matching physical units.

Use independent random seeds and paired experiments where appropriate.

## D. Receiver model

The receiver must not magically access the transmitted complex electric field.

Build an explicit receiver chain:

1. Physical field at the receiver aperture.
2. Optical or other appropriate detection model.
3. Measurement projections.
4. Detector response.
5. Sampling.
6. Noise.
7. Calibration.
8. Reconstruction.
9. Topological or structural feature estimation.
10. Symbol classification.
11. Bit reconstruction.

Where the required physical detector model is not implemented, clearly label the existing receiver as an idealized simulation.

Do not claim real receiver feasibility based on an idealized complex-field input.

---

# 7. Phase V — Repair HX-241 integration

XPOCK must connect to HX-241 through a defined and testable interface.

Inspect the entire integration architecture.

Validate:

- Carrier abstractions.
- Channel models.
- Modulation interfaces.
- Spectral analysis.
- Impairment models.
- Test vectors.
- Schemas.
- Adapters.
- Simulation pipeline.
- Validation pipeline.

Correct dimensional inconsistencies, including the conversion of capacity and coherence bandwidth into network impairment parameters.

Ensure that different media use appropriate physics.

The integration must distinguish:

- Physical propagation.
- Modulation.
- Channel impairment.
- Receiver reconstruction.
- Network transport.
- Network-level performance.

A local encode/decode round trip is not an end-to-end channel simulation.

Implement an actual sequence:

`payload → modulation → physical waveform → channel → receiver observations → reconstruction → demodulation → recovered payload`

Test it with:

- Noiseless channels.
- Additive noise.
- Phase distortion.
- Amplitude distortion.
- Turbulence.
- Sampling errors.
- Timing errors.
- Interference.
- Misalignment.
- Combined impairments.

Measure payload integrity, BER, SER, latency, throughput, and resource usage where meaningful.

Do not claim that XPOCK has replaced or independently implemented a complete communications network.

---

# 8. Phase VI — C++ and Fortran parity

Inspect all C++ and Fortran implementations.

Known issues to investigate:

- The C++ and Fortran skyrmion constructions do not appear to match Python.
- The Fortran angular-spectrum implementation may use inconsistent FFT frequency ordering.
- Build definitions may be incomplete.

Requirements:

- Successful compilation.
- Correct linkage.
- Defined public interfaces.
- Consistent units.
- Consistent boundary conditions.
- Consistent precision assumptions.
- Cross-language numerical tests.

Use shared test vectors.

For equivalent input fields, compare Python, C++, and Fortran outputs within justified numerical tolerances.

Do not declare parity based on matching function names.

---

# 9. Phase VII — Test-suite reconstruction

Rebuild the test architecture.

Inspect every existing test.

Identify:

- Duplicate test collection.
- Incorrect parameterization.
- Skipped tests.
- Weak assertions.
- Broad exception handling.
- Tests that only assert finite output.
- Tests that validate implementation details rather than physical correctness.
- Tests that use unrealistic or inconsistent assumptions.
- Tests that accidentally validate the same defect as the implementation.

Create separate test layers.

### Layer 1 — Unit tests

Validate individual functions and mathematical transformations.

### Layer 2 — Numerical tests

Validate analytic solutions, convergence, precision, stability, and invariants.

### Layer 3 — Physical-model tests

Validate the equations and assumptions used by each physical medium.

### Layer 4 — Communications tests

Validate encoding, channel transmission, receiver reconstruction, BER, and SER.

### Layer 5 — Adversarial tests

Exercise:

- Extreme turbulence.
- Malformed fields.
- NaN and infinity.
- Zero fields.
- Invalid dimensions.
- Detector saturation.
- Dead pixels.
- Undersampling.
- Misalignment.
- Interference.
- Synchronization errors.
- Extreme noise.
- Boundary conditions.
- Numerical overflow.
- Invalid constellation states.

### Layer 6 — Integration tests

Validate complete workflows across package boundaries.

### Layer 7 — Regression tests

Ensure previously corrected defects cannot reappear.

Never weaken an assertion to obtain a passing test.

If a test reveals that the expected physical behaviour was incorrectly specified, investigate the underlying physics and document the correction.

---

# 10. Phase VIII — Scientific reproducibility

Reproduce the results in the existing SKM manuscript.

Investigate every reported number.

Specifically examine:

- Two-state BER.
- Eight-state BER.
- Turbulence dependence.
- Receiver-noise dependence.
- OAM comparisons.
- Intensity comparisons.
- Distance scaling.
- Trial counts.
- Confidence intervals.

Check whether the experiments use the same physical assumptions described in the manuscript.

Correct invalid experiments and regenerate results.

Every experiment must record:

- Source commit.
- Configuration.
- Random seed.
- Dependencies.
- Numerical precision.
- Grid resolution.
- Channel parameters.
- Trial count.
- Raw outputs.
- Analysis procedure.
- Confidence intervals.

The existing manuscript must not retain results that cannot be reproduced.

Do not manufacture physical experimental evidence.

Clearly distinguish:

1. Analytical result.
2. Numerical simulation.
3. Software test.
4. Laboratory experiment.
5. Real-world communication demonstration.

---

# 11. Phase IX — Broader XPOCK research

Do not let SKM dominate the entire project.

Investigate other possible physical information-bearing structures and wave properties.

Potential research directions include:

- Topological invariants.
- Polarization textures.
- Coherence structure.
- Phase singularities.
- Spatial mode structure.
- Temporal wave structure.
- Spectral structure.
- Nonlinear interactions.
- Coupled-wave phenomena.
- Soliton-like structures.
- Other physically measurable invariants.

For every candidate, determine:

1. What physical property carries information?
2. How can it be generated?
3. How does it propagate?
4. What destroys or changes it?
5. What can the receiver measure?
6. Can the receiver reconstruct an unknown symbol?
7. What is the information capacity?
8. What is the energy cost?
9. What are the noise limitations?
10. What prior art already exists?

Do not call an idea novel merely because it has a different name.

Distinguish new implementation from new physical principle.

---

# 12. Phase X — Prior art and intellectual-property review

Conduct a source-backed literature and patent review.

Include direct SKM communications prior art, optical skyrmion propagation, topology detection, generalized topological invariants, coherence-rank encoding, and adjacent physical-wave communication approaches.

Investigate the direct prior art:

Hara, Iwamoto and Sugiura, "Skyrmion Number Modulation in Free-Space Optical Communication" (2026).

Do not claim XPOCK invented SKM for free-space optical communications.

Investigate adjacent patent claims involving coherence rank, topological multiplexing, optical modes, and physical-wave information encoding.

For each relevant reference, record:

- Title.
- Authors or applicants.
- Publication or filing date.
- DOI, patent number, or stable identifier.
- Relevant claims.
- Relationship to XPOCK.
- Whether it is direct prior art or adjacent work.

Do not make unsupported legal conclusions about patent infringement or freedom to operate.

---

# 13. Phase XI — Continuous repair loop

Use this execution cycle:

`inspect → reproduce → identify root cause → implement correction → add regression test → execute → analyse → repeat`

For every defect:

1. Record the affected file and function.
2. Explain the failure mechanism.
3. Establish the expected behaviour.
4. Correct the implementation.
5. Add a test that would have caught the original defect.
6. Run the targeted test.
7. Run the relevant test group.
8. Run the complete test suite when feasible.
9. Record the exact command and result.

Do not stop because one test passes.

Do not batch unrelated changes into one unreviewable patch.

Use small, coherent commits with descriptive messages.

---

# 14. Release gates

The repository is not ready for release until the following gates have evidence.

| Gate | Requirement |
|---|---|
| G0 | Original state preserved and repair branch created |
| G1 | Repository inventory and architecture reconstructed |
| G2 | Packaging and clean installation work |
| G3 | Python imports and CLI work |
| G4 | Core mathematical tests pass |
| G5 | Propagation and turbulence numerical tests pass |
| G6 | Polarization and coherence tests pass |
| G7 | SKM mapping, BER and SER tests pass |
| G8 | Receiver reconstruction tests pass |
| G9 | HX-241 end-to-end channel simulation passes |
| G10 | C++ builds and cross-language tests pass |
| G11 | Fortran builds and cross-language tests pass |
| G12 | Adversarial and regression suites pass |
| G13 | Scientific experiments are reproducible |
| G14 | Manuscript claims match verified results |
| G15 | CI runs successfully from a clean checkout |

A gate can be marked:

- PASS — independently executed and verified.
- FAIL — attempted and unsuccessful.
- BLOCKED — requires an unavailable dependency, environment, instrument, or external decision.
- NOT RUN — not yet attempted.

Never use PASS for an unexecuted task.

---

# 15. Final deliverables

Do not deliver only a report.

Deliver:

1. Corrected source code.
2. Corrected tests.
3. Reproducible packaging.
4. C++ and Fortran build corrections.
5. HX-241 integration corrections.
6. Reproducible experiment scripts.
7. Regenerated numerical results.
8. Updated scientific documentation.
9. Updated manuscript where claims changed.
10. CI configuration.
11. A detailed change log.
12. A release-gate table with actual execution evidence.

At completion, report:

- Which files changed.
- What defects were corrected.
- Which tests were executed.
- Exact passing and failing counts.
- Build results.
- Scientific results reproduced.
- Results that changed.
- Remaining blockers.
- Exact Git commit hashes.

Do not conceal incomplete work.

---

# 16. Immediate starting instructions

Start now.

First, verify the current repository and branch. Preserve the current HEAD.

Then inspect the entire repository and create the dependency map.

After that, begin repairing the highest-impact defects in this order:

1. Packaging and installation.
2. Propagation-distance error.
3. Constellation mapping.
4. BER/SER accounting.
5. Fair power normalization.
6. Intensity detection units.
7. Polarization and coherence correctness.
8. Turbulence model validation.
9. Receiver reconstruction.
10. HX-241 channel integration.
11. C++ and Fortran parity.
12. Test-suite reconstruction.
13. Scientific result reproduction.
14. Manuscript and research-record correction.

You have permission to make ordinary engineering corrections within the repository.

Do not wait for approval for routine bug fixes, tests, refactoring, documentation corrections, or CI setup.

Do not delete research history or rewrite public Git history.

For decisions involving licensing, patent claims, irreversible architectural changes, or deletion of potentially valuable research, document the issue and request owner approval.

**Your objective is a scientifically defensible, reproducible, functioning XPOCK implementation—not a repository that merely looks complete.**

Start executing. Do not respond with another plan.