"""
resonant_inductive_coupling_model.py
====================================
Computational model for HYP-11: resonant inductive coupling (RIC) between
two pocketed smartphones using LC resonance on both transmit and receive
sides to enhance the magnetic near-field beyond the simple dipole (HYP-01).

This is a GENUINELY DIFFERENT mechanism from HYP-01:
  HYP-01: unpowered magnetometer passively senses B-field (1/d^3 dipole)
  HYP-11:  phone B presents a tuned LC resonator (search coil + capacitor)
           that couples to phone A's driven LRA coil. Resonant energy
           transfer enhances the received field by Q_tx * Q_rx at resonance,
           potentially extending range beyond the passive-dipole limit.

Physics (coupled-mode theory):
  Two magnetically coupled LC resonators:
    - Tx: LRA coil (L_tx) driven by AC current, resonates with C_tx
    - Rx: search coil (L_rx, e.g. magnetometer sense coil + external cap)
          resonates with C_rx
  Coupling coefficient k = M / sqrt(L_tx * L_rx), where M = mutual inductance
  At resonance, received voltage enhanced by Q_tx * Q_rx relative to
  uncoupled dipole sensing.
  Range enhancement: B_eff ~ Q_tx * Q_rx * B_dipole, so detectable range
  extends by (Q_tx * Q_rx)^(1/3) since B ~ 1/d^3.

Parameters (documented, not tuned):
  LRA: L ~ 10-100 uH, R ~ 1-10 ohm, Q ~ 20-60 at 135-235 Hz
  Rx search coil: L ~ 1-100 uH, Q ~ 10-100 (tunable with capacitor)
  Coupling: k falls with distance as 1/d^3 (dipole-dipole)

All output is a NUMERICAL PREDICTION — not hardware measurement.
"""

from __future__ import annotations

import json
import math
import random
import sys
from dataclasses import dataclass, field
from typing import List, Tuple, Dict


# ---------------------------------------------------------------------------
# Legitimate physical constants / documented parameters
# ---------------------------------------------------------------------------
MU0 = 4.0e-7 * math.pi           # vacuum permeability, H/m
EARTH_FIELD_U_T = 45.0           # nominal geomagnetic field, uT
DETECTION_SNR_THRESHOLD = 5.0    # required SNR for symbol decision

# LRA / coil parameter ranges (documented smartphone hardware)
LRA_INDUCTANCE_UH = (10.0, 100.0)     # LRA voice-coil inductance, uH
LRA_RESISTANCE_OHM = (1.0, 10.0)      # coil DC resistance, ohm
LRA_Q_RANGE = (20.0, 60.0)            # mechanical+electrical Q at resonance
RX_COIL_INDUCTANCE_UH = (1.0, 200.0)  # receiver search-coil inductance, uH
RX_COIL_Q_RANGE = (10.0, 100.0)       # receiver resonator Q (capacitor-tuned)
F0_RANGE_HZ = (135.0, 235.0)          # LRA mechanical resonance band
CURRENT_RANGE_MA = (50.0, 400.0)      # drive current


@dataclass
class ResonatorParams:
    inductance_h: float
    resistance_ohm: float
    q_factor: float
    f0_hz: float

    @property
    def capacitance_f(self) -> float:
        """Resonating capacitance C = 1 / ((2*pi*f0)^2 * L)."""
        return 1.0 / ((2.0 * math.pi * self.f0_hz) ** 2 * self.inductance_h)

    @property
    def reactance_ohm(self) -> float:
        return 2.0 * math.pi * self.f0_hz * self.inductance_h


@dataclass
class CoupledSystem:
    tx: ResonatorParams
    rx: ResonatorParams
    coupling_k: float          # dimensionless, 0..1
    d_m: float                 # separation, m
    current_a: float           # tx drive current, A


def mutual_inductance_dipole_dipole(
    l_tx_h: float, l_rx_h: float, n_tx: int, n_rx: int,
    r_tx_m: float, r_rx_m: float, d_m: float, theta_rad: float = 0.0
) -> float:
    """
    Mutual inductance between two small magnetic dipoles (loops).
    M = mu0 * (2*pi*r_tx^2 * n_tx) * (2*pi*r_rx^2 * n_rx) * angular_factor / (4*pi*d^3)
    Simplified: M ~ mu0 * A_tx * A_rx * n_tx * n_rx * ang_factor / (2 * d^3)
    where A = pi * r^2 is loop area.
    """
    area_tx = math.pi * r_tx_m ** 2
    area_rx = math.pi * r_rx_m ** 2
    ang_factor = math.sqrt(1.0 + 3.0 * math.cos(theta_rad) ** 2)  # 1..2
    m = (MU0 * area_tx * area_rx * n_tx * n_rx * ang_factor) / (2.0 * d_m ** 3)
    return m


def coupling_coefficient(m_h: float, l_tx_h: float, l_rx_h: float) -> float:
    """k = M / sqrt(L_tx * L_rx), clamped to [0, 1]."""
    k = abs(m_h) / math.sqrt(l_tx_h * l_rx_h) if (l_tx_h > 0 and l_rx_h > 0) else 0.0
    return min(1.0, max(0.0, k))


def ric_received_field_u_t(sys: CoupledSystem) -> Dict[str, float]:
    """
    Received field at the magnetometer through the resonant coupler.

    Uncoupled dipole field at Rx location:
        B_dipole = mu0 * n_tx * I * A_tx * ang_factor / (2 * d^3)  [tesla]

    With resonant coupling, the Rx resonator voltage is enhanced:
        V_rx = j * w * M * I_tx * Q_rx  (approx, at resonance, matched)
    Equivalent field seen by magnetometer:
        B_eff = B_dipole * Q_tx * Q_rx * k  (resonant enhancement)

    Actually the coupled-mode power transfer at resonance:
        P_rx / P_tx ~ k^2 * Q_tx * Q_rx
    And field enhancement ~ sqrt(k^2 * Q_tx * Q_rx) = k * sqrt(Q_tx * Q_rx)
    for voltage. We model B_eff = B_dipole * k * sqrt(Q_tx * Q_rx).

    Returns dict with B_dipole, B_eff, enhancement, snr.
    """
    n_tx = 100  # LRA turns (from HYP-01)
    r_tx = sys.tx.inductance_h  # placeholder; use inductance to infer size
    # Infer coil radius from inductance: L ~ mu0 * n^2 * r / 2 (single-layer loop approx)
    # r ~ 2*L/(mu0*n^2)  — very rough, just for area estimate
    r_tx_inferred = math.sqrt(2.0 * sys.tx.inductance_h / (MU0 * n_tx ** 2)) if n_tx > 0 else 6e-3
    r_tx_inferred = max(r_tx_inferred, 1e-3)  # clamp

    # Dipole field at Rx (on axis, theta=0 for max coupling)
    b_dipole_t = abs(mutual_inductance_dipole_dipole(
        sys.tx.inductance_h, sys.rx.inductance_h, n_tx, 1,
        r_tx_inferred, 3e-3, sys.d_m, 0.0
    ))  # this is M, not B — recompute B directly

    # Direct dipole B-field
    area_tx = math.pi * r_tx_inferred ** 2
    m_dipole = n_tx * sys.current_a * area_tx  # magnetic moment
    b_dipole_t = (MU0 / (4.0 * math.pi)) * (2.0 * m_dipole) / (sys.d_m ** 3)  # axial factor 2
    b_dipole_u_t = abs(b_dipole_t) * 1e6

    # Resonant enhancement
    k = coupling_coefficient(
        mutual_inductance_dipole_dipole(
            sys.tx.inductance_h, sys.rx.inductance_h, n_tx, 1,
            r_tx_inferred, 3e-3, sys.d_m, 0.0
        ), sys.tx.inductance_h, sys.rx.inductance_h
    )
    q_product = sys.tx.q_factor * sys.rx.q_factor
    enhancement = k * math.sqrt(q_product)  # voltage enhancement

    b_eff_u_t = b_dipole_u_t * enhancement

    # SNR vs magnetometer noise (use best available: AK09940A 40 nT = 0.04 uT)
    noise_u_t = 0.04
    snr = b_eff_u_t / noise_u_t if noise_u_t > 0 else float("inf")
    snr_db = 10.0 * math.log10(snr) if snr > 0 else float("-inf")

    return {
        "b_dipole_u_t": b_dipole_u_t,
        "b_eff_u_t": b_eff_u_t,
        "enhancement": enhancement,
        "coupling_k": k,
        "q_product": q_product,
        "snr_db": snr_db,
        "detectable": snr_db >= DETECTION_SNR_THRESHOLD,
    }


def max_reliable_range_ric(
    tx: ResonatorParams, rx: ResonatorParams, current_a: float,
    d_lo_m: float = 0.01, d_hi_m: float = 10.0, n_steps: int = 400,
    theta_rad: float = 0.0
) -> Tuple[float, List[Dict]]:
    """Find max distance where RIC link is detectable (SNR >= 5 dB)."""
    results: List[Dict] = []
    best_d = 0.0
    for i in range(n_steps + 1):
        d = d_lo_m + (d_hi_m - d_lo_m) * i / n_steps
        sys = CoupledSystem(tx, rx, coupling_k=0.0, d_m=d, current_a=current_a)
        r = ric_received_field_u_t(sys)
        r["distance_m"] = d
        results.append(r)
        if r["detectable"]:
            best_d = d
    return best_d, results


# ---------------------------------------------------------------------------
# Sweep drivers
# ---------------------------------------------------------------------------
def sweep_ric_vs_q() -> List[dict]:
    """Range vs Q factor for Tx and Rx resonators."""
    rows: List[dict] = []
    current_a = 0.2  # 200 mA
    for q_tx in (20.0, 40.0, 60.0):
        for q_rx in (10.0, 50.0, 100.0):
            tx = ResonatorParams(50e-6, 5.0, q_tx, 180.0)
            rx = ResonatorParams(50e-6, 2.0, q_rx, 180.0)
            best_d, _ = max_reliable_range_ric(tx, rx, current_a,
                                               d_lo_m=0.01, d_hi_m=20.0,
                                               n_steps=400)
            # enhancement at 3 cm
            sys = CoupledSystem(tx, rx, 0.0, 0.03, current_a)
            r3 = ric_received_field_u_t(sys)
            rows.append({
                "q_tx": q_tx, "q_rx": q_rx, "current_ma": current_a * 1000,
                "max_range_m": round(best_d, 4),
                "max_range_cm": round(best_d * 100, 2),
                "enhancement_at_3cm": round(r3["enhancement"], 3),
                "b_dipole_u_t_at_3cm": round(r3["b_dipole_u_t"], 6),
                "b_eff_u_t_at_3cm": round(r3["b_eff_u_t"], 6),
                "snr_db_at_3cm": round(r3["snr_db"], 2),
                "coupling_k_at_3cm": round(r3["coupling_k"], 6),
                "detectable_at_3cm": r3["detectable"],
            })
    return rows


def sweep_ric_vs_distance() -> List[dict]:
    """RIC B-field enhancement vs distance (fixed Q)."""
    rows: List[dict] = []
    tx = ResonatorParams(50e-6, 5.0, 40.0, 180.0)
    rx = ResonatorParams(50e-6, 2.0, 100.0, 180.0)
    current_a = 0.2
    for d_cm in (1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0):
        sys = CoupledSystem(tx, rx, 0.0, d_cm / 100.0, current_a)
        r = ric_received_field_u_t(sys)
        rows.append({
            "distance_cm": d_cm,
            "b_dipole_u_t": round(r["b_dipole_u_t"], 8),
            "b_eff_u_t": round(r["b_eff_u_t"], 8),
            "enhancement": round(r["enhancement"], 4),
            "snr_db": round(r["snr_db"], 2),
            "detectable": r["detectable"],
            "coupling_k": round(r["coupling_k"], 8),
        })
    return rows


def sweep_ric_vs_current() -> List[dict]:
    """RIC range vs drive current."""
    rows: List[dict] = []
    tx = ResonatorParams(50e-6, 5.0, 40.0, 180.0)
    rx = ResonatorParams(50e-6, 2.0, 100.0, 180.0)
    for i_ma in (50.0, 100.0, 200.0, 400.0):
        best_d, _ = max_reliable_range_ric(tx, rx, i_ma / 1000.0,
                                           d_lo_m=0.01, d_hi_m=20.0, n_steps=400)
        rows.append({
            "current_ma": i_ma,
            "max_range_m": round(best_d, 4),
            "max_range_cm": round(best_d * 100, 2),
        })
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    out = {
        "constants": {
            "MU0_H_per_m": MU0,
            "earth_field_u_t": EARTH_FIELD_U_T,
            "detection_snr_threshold_db": DETECTION_SNR_THRESHOLD,
            "lra_inductance_uh": LRA_INDUCTANCE_UH,
            "lra_resistance_ohm": LRA_RESISTANCE_OHM,
            "lra_q_range": LRA_Q_RANGE,
            "rx_coil_inductance_uh": RX_COIL_INDUCTANCE_UH,
            "rx_coil_q_range": RX_COIL_Q_RANGE,
            "f0_range_hz": F0_RANGE_HZ,
            "current_range_ma": CURRENT_RANGE_MA,
            "rx_noise_u_t": 0.04,  # AK09940A
        },
        "sweep_q": sweep_ric_vs_q(),
        "sweep_distance": sweep_ric_vs_distance(),
        "sweep_current": sweep_ric_vs_current(),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
