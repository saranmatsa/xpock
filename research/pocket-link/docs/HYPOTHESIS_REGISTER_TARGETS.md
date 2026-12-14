# HYPOTHESIS REGISTER — HX-241 PERFORMANCE TARGETS

## Performance targets (NON-NEGOTIABLE, per mission)
| Target | Requirement |
|--------|-------------|
| Direct range per hop | ≥ 1,000 km (actual link, not network-assisted) |
| Throughput | ~500 Mbps sustained usable application data |
| One-way latency | < 20 ms target, 50 ms maximum |
| Round-trip time | distinguish from one-way |
| Multi-hop | A→B→C→D, each hop ~1,000 km, extends network |
| Measurements | throughput, latency, packet loss, reliability, energy, capacity vs hops |
| Subsystems | routing, discovery, synchronization, error correction, congestion control, fault recovery |

## Hypotheses under investigation

| ID | Hypothesis | Status |
|----|-----------|--------|
| HYP-06 | Far-field EM radiation from internal smartphone hardware can close a 1,000 km link at ≥500 Mbps | Pending model |
| HYP-07 | Near-field magnetic induction (LRA coil → magnetometer) can extend to 1,000 km | Pending model |
| HYP-08 | Water/body-mediated conduction can carry data 1,000 km | Pending model |
| HYP-09 | Multi-hop store-and-forward can meet end-to-end latency/throughput across 1,000 km hops | Pending model |
| HYP-10 | Some unconventional internal-hardware mechanism meets all targets simultaneously | Pending model |

## Method (per RULEBOOK)
For each hypothesis: falsifiable statement → physical mechanism + assumptions → evidence (supporting/contradicting, cited) → mathematical/computational model → Python implementation + execution → boundary/sensitivity/failure tests → record code/params/seeds/outputs → classify (supported/rejected/inconclusive/requiring physical validation).

All work is computational theory/modeling. No claim of physical achievement.
