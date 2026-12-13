# XPOCK Mission Execution Log

Branch: `repair/mission` created from `main` (HEAD 3410d4e).
Remote: https://github.com/saranmatsa/xpock.git

## Defects identified (from repository inspection)

| # | File | Defect | Phase |
|---|------|--------|-------|
| 1 | `xpock/src/xpock/wave_info/turbulence.py` | Split-step applies Fresnel kernel H(dz) twice per step → total propagation = 2× configured distance | III.A |
| 2 | `xpock/src/xpock/wave_info/skyrmion_modem.py` | `n_bits = floor(log2(n))`: 5-state constellation uses 2 bits → state index 4 unreachable | IV.A |
| 3 | `xpock/src/xpock/wave_info/ber_simulation.py` | BER counts symbol errors (1 per wrong symbol), not bit errors; `ser = ber`; no confidence bounds | IV.B |
| 4 | `xpock/src/xpock/wave_info/fair_comparison.py` | SKM Ex and Ey each normalized to unit power → 2× launch power vs scalar baselines | IV.C |
| 5 | `xpock/src/xpock/wave_info/ber_simulation.py` | SKM total power = grid area (~4096× scalar baselines) — no joint normalization | IV.C |
| 6 | `xpock/src/cpp/wave_kernels.cpp` + `.hpp` | skyrmion_field: unclamped theta, singular Stokes→Jones mapping; skyrmion_number: finite-difference (not plaquette) — diverges from Python canonical | VI |
| 7 | `xpock/src/fortran/wave_ops.f90` | fresnel_propagate: frequency index `(i - n/2 - 1)` assumes fftshifted layout but fft1d output is unshifted | VI |
| 8 | Root `pyproject.toml` vs `xpock/pyproject.toml` | Competing package definitions; root one broken (where=["src"], no src/, missing README) | II |
| 9 | No `.gitmodules` for ENGINES gitlink | Submodule undocumented | II |
| 10 | No CI workflow; no install/import/CLI smoke tests | Reproducibility | II |

Environment: Python 3.14.6, numpy 2.5.1, scipy 1.18.0, pytest 9.1.1. **No C++/Fortran compiler available** (g++/gfortran/gcc/clang absent) → C++/Fortran build gates (G10/G11) BLOCKED by environment; code fixes still applied.

## Progress
- [ ] Branch created (G0)
- [ ] Fix 1: split-step distance (turbulence.py) + regression test
- [ ] Fix 2: constellation mapping (skyrmion_modem.py) + tests
- [ ] Fix 3: BER/SER independent accounting + CI bounds (ber_simulation.py) + tests
- [ ] Fix 4+5: joint power normalization in fair comparison (fair_comparison.py, ber_simulation.py) + tests
- [ ] Fix 6: C++ skyrmion kernels aligned to Python canonical
- [ ] Fix 7: Fortran frequency ordering fix
- [ ] Fix 8: canonical root pyproject.toml, remove competing xpock/pyproject.toml
- [ ] Fix 9: .gitmodules for ENGINES
- [ ] Fix 10: CI workflow + install/import/CLI smoke tests
- [ ] Phase V: HX-241 end-to-end channel simulation test
- [ ] Phase VIII: reproduce manuscript results, update claims
- [ ] Full test suite execution + release-gate table
