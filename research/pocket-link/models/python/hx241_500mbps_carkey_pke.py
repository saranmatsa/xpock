"""
hx241_500mbps_carkey_pke.py
===========================
Car-key / passive-keyless-entry (PKE) field-interaction analogy, investigated
as a research hypothesis for phone-to-phone communication at the HX-241 targets:

  * Direct range per hop:       >= 1,000 km
  * Throughput:                 ~500 Mbps
  * One-way latency:            < 20 ms target, 50 ms max

Hypothesis: a phone's internal LRA voice coil (driven as an LF magnetic
near-field source) couples to another phone's 3-axis magnetometer (or an
internal passive LC resonator) like a car's PKE LF antenna couples to a
key fob transponder. Could resonant/inductive coupling extend range beyond
the cm-scale near-field limit toward 1,000 km?

Physics modeled:
  1. LF magnetic near field from a small loop: B ~ mu0 N I pi R^2 / (2 d^3)
     (dipole, 1/d^3 decay) — same as near-field magnetic model.
  2. Mutual inductance / coupling coefficient between two coaxial loops:
     k = M / sqrt(L1 L2), M = mu0 * pi * R1^2 R2^2 / (2 d^3) (d >> R)
     Significant power transfer only when k is non-negligible, i.e.
     d comparable to coil size (centimeters to ~1 m for car-scale coils).
  3. Passive LC transponder resonance: f0 = 1/(2 pi sqrt(L C)), Q-factor
     boosts received voltage by Q but Q is bounded by coil resistance and
     load; Q enhancement decays as k -> 0 with distance (1/d^3).
  4. PKE reference: automotive 125 kHz LF wake-up, range ~0.3–1 m, because
     wavelength 2.4 km >> coil size (electrically tiny) and 1/d^3 coupling.

Conclusion expected: car-key/PKE confirms magnetic near-field is a
proximity technology (cm-to-meter), not a km-scale network medium. The
1/d^3 decay cannot be overcome by resonance because Q-factor boost
multiplies a field that is already below noise at meter scale.

All constants legitimate; parameters swept, not tuned. NUMERICAL
PREDICTION only — not hardware measurement.

Citations:
- Automotive PKE 125 kHz LF magnetic + 3-axis magnetometer — Microchip
  application note
- Mutual inductance of coaxial loops / coupling coefficient: standard
  EM / inductive power transfer theory
- Biot-Savart small-loop field: standard EM theory
- Magnetometer specs: AK0991x / BMM350 / AK09940A — AKM/Bosch datasheets
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Legitimate physical constants (not tuned)
# ---------------------------------------------------------------------------
C_MPS = 299_792_458.0          # speed of light, m/s
MU0 = 4.0e-7 * math.pi         # vacuum permeability, H/m
TARGET_RANGE_KM = 1_000.0
TARGET_CAPACITY_BPS = 500e6    # 500 Mbps
TARGET_LATENCY_MAX_MS = 50.0

# Magnetometer noise floors (documented, datasheet values, µT rms)
MAG_NOISE_UT = {"AK0991x": 0.15, "BMM350": 0.19, "AK09940A": 0.04}
DETECTION_FLOOR_UT = 1.0     # conservative reference, µT

# Automotive PKE reference (documented, not tuned)
PKE_LF_FREQ_HZ = 125e3       # 125 kHz LF wake-up carrier
PKE_LF_WAVELENGTH_M = C_MPS / PKE_LF_FREQ_HZ  # ~2.4 km
PKE_RANGE_M = (0.3, 1.0)     # typical PKE LF wake-up range, m


@dataclass
class LoopParams:
    n_turns: int
    radius_m: float
    wire_resistance_ohm: float  # DC resistance of coil wire


@dataclass
class PkeResult:
    distance_m: float
    distance_km: float
    b_tx_ut: float
    coupling_coefficient: float
    mutual_inductance_h: float
    rx_voltage_uv: float  # induced voltage in receiver loop, microvolts
    snr_db: float
    detectable: bool
    q_factor_tx: float
    q_factor_rx: float
    meets_range: bool
    meets_capacity: bool
    all_targets_met: bool


# ---------------------------------------------------------------------------
# Core computations
# ---------------------------------------------------------------------------
def loop_inductance_h(n_turns: int, radius_m: float,
                      wire_radius_m: float = 5e-4) -> float:
    """Approximate self-inductance of a single-layer circular loop (N turns):
    L ~ mu0 * N^2 * R * (ln(8R/r_wire) - 2), Henrys. Wheeler-like."""
    if radius_m <= 0:
        return 0.0
    return (MU0 * n_turns * n_turns * radius_m *
            (math.log(8.0 * radius_m / wire_radius_m) - 2.0))


def mutual_inductance_coaxial_loops(d_m: float, loop1: LoopParams,
                                    loop2: LoopParams) -> float:
    """
    Mutual inductance between two coaxial circular loops, d >> R (dipole
    approximation): M = mu0 * pi * N1 N2 R1^2 R2^2 / (2 d^3).
    Exact elliptic-integral form reduces to this in the far near-field.
    """
    r1, r2 = loop1.radius_m, loop2.radius_m
    if d_m <= 0 or r1 <= 0 or r2 <= 0:
        return 0.0
    return (MU0 * math.pi * loop1.n_turns * loop2.n_turns *
            r1 * r1 * r2 * r2 / (2.0 * d_m ** 3))


def coupling_coefficient(d_m: float, loop1: LoopParams,
                         loop2: LoopParams) -> float:
    """k = M / sqrt(L1 L2). Significant inductive coupling requires
    k non-negligible -> d comparable to coil radius."""
    m = mutual_inductance_coaxial_loops(d_m, loop1, loop2)
    l1 = loop_inductance_h(loop1.n_turns, loop1.radius_m)
    l2 = loop_inductance_h(loop2.n_turns, loop2.radius_m)
    if l1 <= 0 or l2 <= 0:
        return 0.0
    return m / math.sqrt(l1 * l2)


def q_factor(f_hz: float, inductance_h: float, resistance_ohm: float) -> float:
    """Q = 2 pi f L / R. Bounded by coil wire resistance and losses."""
    if resistance_ohm <= 0:
        return float("inf")
    return 2.0 * math.pi * f_hz * inductance_h / resistance_ohm


def evaluate_pke(d_m: float, loop_tx: LoopParams, loop_rx: LoopParams,
                 f_hz: float, tx_current_a: float,
                 magnetometer: str = "BMM350") -> PkeResult:
    """Full PKE-style inductive link evaluation at distance d."""
    m = mutual_inductance_coaxial_loops(d_m, loop_tx, loop_rx)
    k = coupling_coefficient(d_m, loop_tx, loop_rx)
    # Transmit B-field at receiver (on axis, small loop)
    r_tx = loop_tx.radius_m
    b_tx = (MU0 * loop_tx.n_turns * tx_current_a * r_tx * r_tx /
            (2.0 * (r_tx * r_tx + d_m * d_m) ** 1.5))  # tesla
    b_tx_ut = b_tx * 1e6
    # Induced voltage in receiver loop: V = -d(Phi)/dt ~ 2 pi f M I
    # (open-circuit, flux through receiver from TX current)
    rx_voltage_v = 2.0 * math.pi * f_hz * m * tx_current_a
    rx_voltage_uv = rx_voltage_v * 1e6
    l_rx = loop_inductance_h(loop_rx.n_turns, loop_rx.radius_m)
    q_tx = q_factor(f_hz, loop_inductance_h(loop_tx.n_turns,
                                            loop_tx.radius_m),
                    loop_tx.wire_resistance_ohm)
    q_rx = q_factor(f_hz, l_rx, loop_rx.wire_resistance_ohm)
    noise_ut = MAG_NOISE_UT.get(magnetometer, 0.19)
    # SNR: compare induced field-equivalent to magnetometer noise.
    # Convert induced voltage to equivalent B via receiver loop area:
    # B_equiv = V / (2 pi f * A_rx * N_rx)
    a_rx = math.pi * loop_rx.radius_m ** 2
    b_equiv_ut = (rx_voltage_v /
                  (2.0 * math.pi * f_hz * a_rx * loop_rx.n_turns)) * 1e6 \
        if (f_hz > 0 and a_rx > 0) else 0.0
    snr_db = 20.0 * math.log10(b_equiv_ut / noise_ut) if b_equiv_ut > 0 else \
        float("-inf")
    detectable = b_tx_ut >= DETECTION_FLOOR_UT

    # Throughput bound: LF carrier at f_hz; symbol rate << f_hz for LF,
    # and magnetometer ORD caps symbol rate anyway (~hundreds of Hz)
    max_symbol_rate = min(f_hz / 100.0, 1250.0)  # very generous
    max_throughput_bps = max_symbol_rate * 8.0  # 8 bits/symbol generous

    meets_range = detectable and d_m <= TARGET_RANGE_KM * 1000.0
    meets_capacity = max_throughput_bps >= TARGET_CAPACITY_BPS
    all_met = meets_range and meets_capacity

    return PkeResult(
        distance_m=d_m, distance_km=d_m / 1000.0,
        b_tx_ut=round(b_tx_ut, 6),
        coupling_coefficient=round(k, 9),
        mutual_inductance_h=round(m, 3),
        rx_voltage_uv=round(rx_voltage_uv, 6),
        snr_db=round(snr_db, 2),
        q_factor_tx=round(q_tx, 2) if q_tx != float("inf") else None,
        q_factor_rx=round(q_rx, 2) if q_rx != float("inf") else None,
        detectable=detectable,
        meets_range=meets_range,
        meets_capacity=meets_capacity,
        all_targets_met=all_met,
    )


def max_inductive_range(loop_tx: LoopParams, loop_rx: LoopParams,
                        f_hz: float, tx_current_a: float,
                        d_lo_m: float = 1e-4, d_hi_m: float = 10.0,
                        iters: int = 60) -> float:
    """Bisection: max distance where B >= detection floor."""

    def b_ut_at(d_m: float) -> float:
        r = loop_tx.radius_m
        b = (MU0 * loop_tx.n_turns * tx_current_a * r * r /
             (2.0 * (r * r + d_m * d_m) ** 1.5))
        return b * 1e6

    if b_ut_at(d_lo_m) < DETECTION_FLOOR_UT:
        return 0.0
    lo, hi = d_lo_m, d_hi_m
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        if b_ut_at(mid) >= DETECTION_FLOOR_UT:
            lo = mid
        else:
            hi = mid
    return lo


# ---------------------------------------------------------------------------
# Sweep drivers
# ---------------------------------------------------------------------------
def sweep_pke_vs_distance() -> List[dict]:
    """PKE-style inductive coupling vs distance: phone-scale loops,
    car-scale loops for reference; 1 cm to 1,000 km."""
    rows: List[dict] = []
    # Phone-scale: LRA coil, small
    phone_tx = LoopParams(n_turns=100, radius_m=6e-3,
                          wire_resistance_ohm=5.0)
    phone_rx = LoopParams(n_turns=100, radius_m=6e-3,
                          wire_resistance_ohm=5.0)
    # Car-scale PKE reference: larger LF loop
    car_tx = LoopParams(n_turns=50, radius_m=0.15,
                        wire_resistance_ohm=0.5)
    car_rx = LoopParams(n_turns=20, radius_m=0.02, wire_resistance_ohm=0.2)
    f_hz = PKE_LF_FREQ_HZ
    tx_current_a = 0.2
    dists_m = (0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 3.0, 10.0, 100.0,
               1000.0, 1e5, 1e6)
    for label, lt, lr in (("phone-phone", phone_tx, phone_rx),
                          ("car-key-PKE", car_tx, car_rx)):
        for d in dists_m:
            res = evaluate_pke(d, lt, lr, f_hz, tx_current_a)
            rows.append({
                "config": label,
                "distance_m": d,
                "distance_km": d / 1000.0,
                "frequency_hz": f_hz,
                "wavelength_m": round(PKE_LF_WAVELENGTH_M, 2),
                "b_tx_ut": res.b_tx_ut,
                "coupling_coefficient": res.coupling_coefficient,
                "mutual_inductance_h": res.mutual_inductance_h,
                "rx_voltage_uv": res.rx_voltage_uv,
                "snr_db": res.snr_db,
                "q_factor_tx": res.q_factor_tx,
                "q_factor_rx": res.q_factor_rx,
                "detectable": res.detectable,
                "meets_range": res.meets_range,
                "meets_capacity": res.meets_capacity,
                "all_targets_met": res.all_targets_met,
            })
    return rows


def sweep_q_factor_boost() -> List[dict]:
    """Q-factor boost does not overcome 1/d^3: induced voltage scales with
    Q but the underlying field decays as 1/d^3. Sweep Q at fixed distance."""
    rows: List[dict] = []
    d_m = 1.0  # 1 m — already beyond phone near-field
    f_hz = PKE_LF_FREQ_HZ
    tx_current_a = 0.2
    # TX loop fixed; vary RX wire resistance to change Q
    base_loop = LoopParams(n_turns=100, radius_m=6e-3,
                           wire_resistance_ohm=5.0)
    for r_ohm in (0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 100.0):
        loop_rx = LoopParams(n_turns=100, radius_m=6e-3,
                             wire_resistance_ohm=r_ohm)
        res = evaluate_pke(d_m, base_loop, loop_rx, f_hz, tx_current_a)
        rows.append({
            "distance_m": d_m,
            "frequency_hz": f_hz,
            "rx_wire_resistance_ohm": r_ohm,
            "q_factor_rx": res.q_factor_rx,
            "rx_voltage_uv": res.rx_voltage_uv,
            "snr_db": res.snr_db,
            "detectable": res.detectable,
            "note": "Q boost raises voltage linearly but field is already "
                    "below noise at 1 m for phone-scale coils",
        })
    return rows


def pke_reference_summary() -> dict:
    """Automotive PKE reference parameters (documented, not tuned)."""
    return {
        "analogy": "automotive passive keyless entry (PKE)",
        "lf_carrier_hz": PKE_LF_FREQ_HZ,
        "lf_wavelength_m": round(PKE_LF_WAVELENGTH_M, 2),
        "typical_wakeup_range_m": PKE_RANGE_M,
        "mechanism": (
            "125 kHz LF magnetic near field from car antenna wakes passive "
            "LC transponder in key fob; fob replies via UHF (~315/433 MHz)"),
        "physics_limit": (
            "wavelength 2.4 km >> coil size -> electrically tiny radiator; "
            "mutual inductance and coupling coefficient decay as 1/d^3; "
            "significant coupling only within ~1 m"),
        "conclusion": (
            "Car-key/PKE analogy confirms magnetic near-field inductive "
            "coupling is a proximity technology (sub-meter to ~meter), not "
            "a km-scale link. Resonant Q-factor boost cannot extend it to "
            "1,000 km because the underlying field decays as 1/d^3."),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    out = {
        "constants": {
            "c_mps": C_MPS,
            "mu0": MU0,
            "pke_lf_freq_hz": PKE_LF_FREQ_HZ,
            "pke_lf_wavelength_m": round(PKE_LF_WAVELENGTH_M, 2),
            "detection_floor_ut": DETECTION_FLOOR_UT,
            "magnetometer_noise_ut": MAG_NOISE_UT,
            "target_range_km": TARGET_RANGE_KM,
            "target_capacity_bps": TARGET_CAPACITY_BPS,
        },
        "pke_reference": pke_reference_summary(),
        "sweep_pke_vs_distance": sweep_pke_vs_distance(),
        "sweep_q_factor_boost": sweep_q_factor_boost(),
        "max_inductive_range_phone_phone_m": round(
            max_inductive_range(
                LoopParams(n_turns=100, radius_m=6e-3,
                           wire_resistance_ohm=5.0),
                LoopParams(n_turns=100, radius_m=6e-3,
                           wire_resistance_ohm=5.0),
                PKE_LF_FREQ_HZ, 0.2), 4),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
