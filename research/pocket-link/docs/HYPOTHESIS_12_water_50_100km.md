# HYPOTHESIS HYP-12 — WATER-BASED COMMUNICATION AT 50-100 KM HOP: CONDUCTION WORKS ONLY WITH m² ELECTRODES + GROUND RETURN; NOT VIABLE WITH BARE-SERVER HARDWARE

## 1. Falsifiable hypothesis
**HYP-12:** Water can serve as the propagation medium for a 50-100 km communication hop between two bare servers (CPU + transistors only, no radio/speaker/mic/camera/screen/external hardware), using water either as (a) a galvanic conduction medium (electrodes in contact with water) or (b) an EM propagation medium (skin-depth penetration).

**Null hypothesis H0-12:** Water's conductivity causes either (a) electrode-interface blockade that kills galvanic current at server-scale electrodes, or (b) skin-depth attenuation that blocks EM at 50-100 km except at mHz frequencies requiring km-scale antennas. Neither works with bare-server hardware.

**Falsification condition:** If the modeled received SNR at 50 km and 100 km is below 5 dB for all permissible server-scale parameters (electrode area ≤ server PCB scale, voltage ≤ logic-level, no km-scale antenna, no Earth/ground return), HYP-12 is rejected. If any bare-server-compatible configuration achieves SNR ≥ 5 dB at 50-100 km, HYP-12 is supported.

## 2. Physical mechanisms investigated

| Mechanism | Water's role | Hardware needed | Physics |
|---|---|---|---|
| W1a Galvanic monopole-monopole | Conduction medium (ionic current) | Electrodes in water + Earth ground return at both ends | V(L) = ρ·I/(2π·L), falls as 1/L |
| W1b Galvanic dipole-dipole | Conduction medium | Two electrodes per server in water | V ~ 1/L³ |
| W2 EM wave through water | EM propagation medium | Antenna + transmitter | Skin depth δ = √(2/(σ·ω·μ)) |

## 3. Mathematical model
`models/python/water_hop_model.py`
- Galvanic: electrode-electrolyte interface (double-layer C_dl, charge-transfer R_ct), spreading resistance ρ/(4r), water-path resistance, hemispherical spreading field E = ρ·I/(2π·r²), thermal + electrode noise
- EM: skin depth δ = √(2/(σ·ω·μ)), power attenuation dB/km

Water parameters (documented, not tuned):
- Fresh water: σ=0.01 S/m, εᵣ=80
- Sea water: σ=5 S/m, εᵣ=80 (ITU-R P.527 world average)
- Pure water: σ=1e-6 S/m (idealized lower bound)

## 4. Executed results

### W2: EM wave through water at 50 & 100 km
| Water | f (Hz) | Skin depth | Att. at 50 km | Att. at 100 km | Survives <50 dB? |
|---|---|---|---|---|---|
| Fresh | 0.001 | 159 km | 5.5 dB | 10.9 dB | YES |
| Fresh | 0.01 | 50 km | 17.3 dB | 34.5 dB | YES |
| Fresh | 0.1 | 15.9 km | 54.6 dB | 109 dB | NO |
| Sea | 0.001 | 7.1 km | 122 dB | 244 dB | NO |
| Pure | 10 | 159 km | 5.5 dB | 10.9 dB | YES |

**BUT:** At 0.001-0.01 Hz, wavelength = 316-1000 km. A server-scale antenna is electrically infinitesimal → radiation resistance → ~0. Cannot radiate detectable power. US Navy ELF (76 Hz) needed 28-45 km antenna arrays at 0.016-0.03 bps [navy-radio.org; FAS]. **EM through water requires km-scale antennas — not bare-server hardware.**

### W1a: Galvanic monopole-monopole (best case, 1/L falloff), 1 cm² electrodes, 5 V, 10 Hz
| Water | 1 km | 10 km | 50 km | 100 km |
|---|---|---|---|---|
| Fresh | SNR -28 dB | SNR -48 dB | SNR -62 dB | SNR -68 dB |
| Sea | SNR -82 dB | SNR -102 dB | SNR -116 dB | SNR -122 dB |
| Pure | SNR +2.5 dB | SNR -18 dB | SNR -31 dB | SNR -38 dB |

**1 cm² electrodes (server PCB trace scale): NOT detectable at 50-100 km** in fresh or sea water. Pure water marginal at 1 km only.

### W1b: Galvanic dipole-dipole
SNR -300 to -500 dB at all distances. **Completely dead.**

### W1a Best case: large electrodes, fresh water, monopole
| Electrode area | Radius | Distance | TX voltage | SNR | Detectable? |
|---|---|---|---|---|---|
| 1 cm² | 6 mm | 50 km | 5 V | -62 dB | NO |
| 0.01 m² (10 cm×10 cm) | 5.6 cm | 50 km | 100 V | +23 dB | YES |
| 0.1 m² (~31 cm×31 cm) | 17.8 cm | 50 km | 5 V | +26 dB | YES |
| 1 m² (1 m×1 m plate) | 56 cm | 50 km | 5 V | +54 dB | YES |
| 10 m² | 1.78 m | 50 km | 5 V | +78 dB | YES |
| 1 m² | 56 cm | 100 km | 5 V | +48 dB | YES |

**Galvanic conduction works at 50-100 km but ONLY with:**
1. Large electrodes (0.01-10 m² metal plates) in direct contact with water
2. Earth/ground return connection at both ends (monopole config)
3. Moderate-to-high voltage (5-1000 V)
4. Fresh water (sea water is far worse)

## 5. Classification: REJECTED for bare-server hardware

HYP-12 is **rejected** for the stated constraint ("just 2 servers, a transistor, a CPU, nothing else"):

**EM through water:** Attenuation survives only at mHz frequencies (0.001-0.01 Hz in fresh water), but wavelength is 316-1000 km. A server has no km-scale antenna — radiation resistance is ~0. Cannot radiate detectable power. Same fundamental barrier as US Navy ELF (28-45 km antenna arrays).

**Galvanic conduction:** With server-scale electrodes (1 cm² PCB trace), SNR is -62 dB at 50 km fresh water — undetectable. Only m²-scale electrodes + Earth ground return + 5-1000 V work, and that is **external hardware**, not "just a transistor and CPU."

Sea water is worse than fresh water at every point (higher conductivity → lower skin depth → more EM attenuation; lower resistivity → but electrode interface still dominates galvanic).

## 6. Boundary / sensitivity / failure cases tested (simulation)
- Electrode area 1 cm² → 10 m²: 1 cm² fails; 0.01 m²+ works at 50-100 km with ≥100 V
- TX voltage 5 V → 1000 V: helps but can't overcome 1 cm² electrode interface impedance
- Water type: fresh > pure > sea (sea worst for EM; fresh best for galvanic)
- Frequency 10 Hz (galvanic): lower f increases double-layer blockade (worse), higher f doesn't help water path (resistive)
- Config: monopole (1/L) > monopole-dipole (1/L²) > dipole-dipole (1/L³)

## 7. Honest statement
Water-based 50-100 km communication is **physically possible** but **not with bare-server hardware**. It requires:
- m²-scale electrodes immersed in water (external hardware)
- Earth/ground return conductors at both ends (external hardware)
- High-voltage drive (external hardware)
- Fresh water medium (not always available)

This violates the "just a transistor and CPU / no external hardware" constraint. Water is not the viable path for the stated problem.

## 8. What this means for the overall mission
Every mechanism tested against the 50-100 km / bare-server constraint has failed:
- HYP-01 Magnetic NFMI: cm-to-decimeter range (max ~21 cm with RIC)
- HYP-06 Far-field EM: 10 Mbps max at 1,000 km, needs GW-scale TX power
- HYP-07 Near-field magnetic: below noise by 427 dB at 1,000 km
- HYP-08 Water (EM/acoustic/seismic): acoustic needs prohibited transducers; EM blocked by water conductivity
- HYP-12 Water conduction/EM at 50-100 km: needs m² electrodes + ground return; EM needs km-scale antenna

There is **no known mechanism** that gives a 50-100 km hop between two bare servers using only transistors/CPU with no external hardware, no radio, no antenna, no speakers/mics, and no screens. This is a fundamental physics limit, not an engineering gap.
