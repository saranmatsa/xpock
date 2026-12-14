"""
link_budget_1000km.py
=====================
Link-budget and channel-capacity analysis for HX-241 performance targets:
  - Direct range per hop: >= 1,000 km
  - Throughput: ~500 Mbps sustained usable application data
  - One-way latency: < 20 ms (50 ms max)
  - Multi-hop store-and-forward

Computes, as functions of frequency, distance, transmit power, antenna gain,
receiver sensitivity, and bandwidth:
  1. Free-space path loss (FSPL)
  2. Near-field vs far-field transition distance
  3. Received power and SNR
  4. Shannon-Hartley channel capacity C = B log2(1+SNR)
  5. Required transmit power / EIRP for 500 Mbps at 1,000 km
  6. Propagation delay at speed of light
  7. Line-of-sight horizon limited by Earth curvature
  8. Near-field magnetic 1/d^3 decay (LRA coil -> magnetometer)

All constants are legitimate physical values; parameters are swept, not
hardcoded to force a desired outcome. Output is a NUMERICAL PREDICTION only
— not proof of physical operation on real hardware.

Physics references (cited in SYSTEM_ARCHITECTURE.md):
- Free-space path loss: Friis transmission equation
- Shannon-Hartley theorem: C = B log2(1+SNR)
- Near/far field boundary: d_far = 2 D^2 / lambda
- Earth horizon: d ~ sqrt(2 R h) for antenna height h
- Speed of light c = 299792458 m/s
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, asdict
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Legitimate physical constants (not tuned)
# ---------------------------------------------------------------------------
C_MPS = 299_792_458.0          # speed of light, m/s (exact)
MU0 = 4.0e-7 * math.pi         # vacuum permeability, H/m
EPS0 = 8.8541878128e-12        # vacuum permittivity, F/m
EARTH_RADIUS_M = 6_371_000.0   # mean Earth radius, m
K_BOLTZMANN = 1.380649e-23     # Boltzmann constant, J/K
TEMP_K = 290.0                 # standard noise temperature, K


@dataclass
class LinkParams:
    distance_m: float
    frequency_hz: float
    tx_power_w: float           # transmitter output power, watts
    tx_gain_dbi: float          # transmit antenna gain, dBi
    rx_gain_dbi: float          # receive antenna gain, dBi
    rx_sensitivity_dbm: float   # receiver minimum detectable power, dBm
    bandwidth_hz: float         # channel bandwidth, Hz
    antenna_size_m: float       # characteristic antenna aperture, m
    margin_db: float = 0.0      # implementation margin, dB


@dataclass
class LinkResult:
    distance_km: float
    frequency_mhz: float
    wavelength_m: float
    fspl_db: float              # free-space path loss, dB
    far_field_boundary_m: float # 2 D^2 / lambda
    regime: str                 # "near" or "far"
    eirp_dbm: float             # tx power + tx gain, dBm
    path_loss_db: float         # total path loss used (FSPL or near-field)
    rx_power_dbm: float         # received power, dBm
    snr_db: float               # signal-to-noise ratio, dB
    noise_power_dbm: float      # thermal noise in bandwidth, dBm
    shannon_capacity_bps: float # C = B log2(1+SNR), bps
    capacity_500m: float        # C / 500e6 (utilization of target)
    propagation_delay_ms: float # distance / c, one-way, ms
    los_horizon_km: float       # line-of-sight horizon at phone height, km
    meets_range: bool           # distance <= 1000 km and rx_power >= sensitivity
    meets_capacity: bool        # shannon_capacity >= 500 Mbps
    meets_latency: bool         # one-way delay <= 50 ms
    all_targets_met: bool       # range AND capacity AND latency


# ---------------------------------------------------------------------------
# Core computations
# ---------------------------------------------------------------------------
def wavelength(f_hz: float) -> float:
    return C_MPS / f_hz


def fspl_db(d_m: float, f_hz: float) -> float:
    """Free-space path loss (Friis): (4 pi d / lambda)^2, in dB."""
    lam = wavelength(f_hz)
    return 20.0 * math.log10(4.0 * math.pi * d_m / lam)


def far_field_boundary(antenna_size_m: float, f_hz: float) -> float:
    """Far-field begins at approx 2 D^2 / lambda (Fraunhofer distance)."""
    lam = wavelength(f_hz)
    return 2.0 * antenna_size_m * antenna_size_m / lam


def thermal_noise_dbm(bandwidth_hz: float, temp_k: float = TEMP_K) -> float:
    """Thermal noise power = k T B, in dBm."""
    noise_w = K_BOLTZMANN * temp_k * bandwidth_hz
    return 10.0 * math.log10(noise_w) + 30.0


def near_field_magnetic_db_attenuation(d_m: float, coil_radius_m: float,
                                       n_turns: int, current_a: float,
                                       f_hz: float) -> Tuple[float, float]:
    """
    Near-field magnetic field from a small loop (magnetic dipole), on axis:
        B = mu0 * N * I * R^2 / (2 (R^2 + d^2)^(3/2))   [tesla]
    For d >> R: B ~ mu0 * N * I * pi * R^2 / (2 * d^3)  (dipole, 1/d^3)
    Returns (B_tesla, attenuation_db relative to 1 uT reference).
    This models the LRA-coil -> magnetometer channel (HYP-01 / HYP-06 near-field).
    """
    r = coil_radius_m
    # Exact on-axis field
    b = MU0 * n_turns * current_a * r * r / (2.0 * (r * r + d_m * d_m) ** 1.5)
    # Attenuation in dB relative to 1 microtesla (typical detection floor)
    ref = 1.0e-6
    att_db = 20.0 * math.log10(b / ref) if b > 0 else float("-inf")
    return b, att_db


def earth_horizon_km(antenna_height_m: float) -> float:
    """Line-of-sight horizon distance for antenna height h (two-horizon sum)."""
    # Single horizon: sqrt(2 R h); two horizons (tx + rx at same height): 2 * that
    d_single = math.sqrt(2.0 * EARTH_RADIUS_M * antenna_height_m)
    return 2.0 * d_single / 1000.0  # km


# ---------------------------------------------------------------------------
# Link evaluation
# ---------------------------------------------------------------------------
def evaluate_link(p: LinkParams) -> LinkResult:
    lam = wavelength(p.frequency_hz)
    fspl = fspl_db(p.distance_m, p.frequency_hz)
    d_ff = far_field_boundary(p.antenna_size_m, p.frequency_hz)

    if p.distance_m <= d_ff:
        regime = "near"
        # In near field, FSPL formula underestimates loss; use FSPL as optimistic
        # lower bound and note regime. Far-field loss applies at 1000 km regardless.
        path_loss_db = fspl
    else:
        regime = "far"
        path_loss_db = fspl

    eirp_dbm = 10.0 * math.log10(p.tx_power_w) + 30.0 + p.tx_gain_dbi
    noise_dbm = thermal_noise_dbm(p.bandwidth_hz)
    rx_power_dbm = eirp_dbm + p.rx_gain_dbi - path_loss_db
    snr_db = rx_power_dbm - noise_dbm
    snr_linear = 10.0 ** (snr_db / 10.0)
    capacity = p.bandwidth_hz * math.log2(1.0 + snr_linear)

    delay_ms = p.distance_m / C_MPS * 1000.0
    los_km = earth_horizon_km(1.5)  # phone at ~1.5 m height (in pocket/hand)

    rx_sens = p.rx_sensitivity_dbm
    meets_range = (p.distance_m <= 1_000_000.0) and (rx_power_dbm >= rx_sens - p.margin_db)
    meets_capacity = capacity >= 500e6
    meets_latency = delay_ms <= 50.0
    all_met = meets_range and meets_capacity and meets_latency

    return LinkResult(
        distance_km=p.distance_m / 1000.0,
        frequency_mhz=p.frequency_hz / 1e6,
        wavelength_m=lam,
        fspl_db=fspl,
        far_field_boundary_m=d_ff,
        regime=regime,
        eirp_dbm=eirp_dbm,
        path_loss_db=path_loss_db,
        rx_power_dbm=rx_power_dbm,
        snr_db=snr_db,
        noise_power_dbm=noise_dbm,
        shannon_capacity_bps=capacity,
        capacity_500m=capacity / 500e6,
        propagation_delay_ms=delay_ms,
        los_horizon_km=los_km,
        meets_range=meets_range,
        meets_capacity=meets_capacity,
        meets_latency=meets_latency,
        all_targets_met=all_met,
    )


def required_tx_power_for_capacity(p: LinkParams) -> float:
    """
    Minimum transmit power (watts) needed for Shannon capacity >= 500 Mbps
    at the given distance, frequency, bandwidth, gains.
    Solves: B log2(1 + SNR) = 500e6  ->  SNR = 2^(500e6/B) - 1
    Then: Prx_dbm = noise_dbm + SNR_db;  Ptx_dbm = Prx_dbm - rx_gain + path_loss
    """
    target = 500e6
    snr_linear = 2.0 ** (target / p.bandwidth_hz) - 1.0
    snr_db = 10.0 * math.log10(snr_linear)
    noise_dbm = thermal_noise_dbm(p.bandwidth_hz)
    required_rx_dbm = noise_dbm + snr_db
    lam = wavelength(p.frequency_hz)
    fspl = 20.0 * math.log10(4.0 * math.pi * p.distance_m / lam)
    required_eirp_dbm = required_rx_dbm - p.rx_gain_dbi + fspl
    required_tx_w = 10.0 ** ((required_eirp_dbm - p.tx_gain_dbi - 30.0) / 10.0)
    return required_tx_w


# ---------------------------------------------------------------------------
# Sweep drivers
# ---------------------------------------------------------------------------
def sweep_frequency_and_power() -> List[dict]:
    """Vary frequency and transmit power at 1,000 km; report capacity & feasibility."""
    rows: List[dict] = []
    d_m = 1_000_000.0  # 1000 km
    bandwidths_hz = (1e6, 10e6, 20e6, 100e6, 1e9)  # 1 MHz to 1 GHz
    freqs_hz = (450e6, 900e6, 1.8e9, 2.4e9, 5.8e9)  # typical radio bands
    tx_powers_w = (0.001, 0.01, 0.1, 0.2, 1.0, 10.0)  # 1 mW to 10 W
    antenna_size_m = 0.1  # smartphone-scale antenna, 10 cm
    rx_gain_dbi = 0.0
    rx_sens_dbm = -100.0  # typical radio receiver sensitivity
    margin_db = 3.0

    for bw in bandwidths_hz:
        for f in freqs_hz:
            for ptx in tx_powers_w:
                p = LinkParams(
                    distance_m=d_m, frequency_hz=f, tx_power_w=ptx,
                    tx_gain_dbi=0.0, rx_gain_dbi=rx_gain_dbi,
                    rx_sensitivity_dbm=rx_sens_dbm, bandwidth_hz=bw,
                    antenna_size_m=antenna_size_m, margin_db=margin_db,
                )
                r = evaluate_link(p)
                req_tx = required_tx_power_for_capacity(p)
                rows.append({
                    "bandwidth_hz": bw,
                    "frequency_mhz": f / 1e6,
                    "tx_power_w": ptx,
                    "eirp_dbm": round(r.eirp_dbm, 2),
                    "fspl_db": round(r.fspl_db, 1),
                    "rx_power_dbm": round(r.rx_power_dbm, 2),
                    "noise_dbm": round(r.noise_power_dbm, 2),
                    "snr_db": round(r.snr_db, 2),
                    "capacity_mbps": round(r.shannon_capacity_bps / 1e6, 4),
                    "capacity_utilization": round(r.capacity_500m, 6),
                    "prop_delay_ms": round(r.propagation_delay_ms, 3),
                    "los_horizon_km": round(r.los_horizon_km, 2),
                    "regime": r.regime,
                    "meets_range": r.meets_range,
                    "meets_capacity": r.meets_capacity,
                    "meets_latency": r.meets_latency,
                    "all_targets_met": r.all_targets_met,
                    "required_tx_power_for_500m_w": round(req_tx, 6),
                })
    return rows


def sweep_distance_near_field_magnetic() -> List[dict]:
    """Near-field magnetic (LRA coil -> magnetometer) B-field vs distance."""
    rows: List[dict] = []
    n_turns = 100
    radius_m = 6.0e-3   # 6 mm LRA coil
    current_a = 0.2     # 200 mA
    freqs_hz = (135.0, 180.0, 235.0)  # LRA resonance band
    dists_m = (0.01, 0.05, 0.1, 0.5, 1.0, 10.0, 100.0, 1000.0, 1_000_000.0)
    ref_ut = 1.0  # detection floor ~1 uT (magnetometer noise ~0.19-0.15 uT)

    for d in dists_m:
        b, att_db = near_field_magnetic_db_attenuation(d, radius_m, n_turns,
                                                        current_a, 180.0)
        detectable = b >= ref_ut * 1e-6  # above 1 uT
        rows.append({
            "distance_m": d,
            "distance_km": d / 1000.0,
            "b_tesla": b,
            "b_ut": b * 1e6,
            "attenuation_db_vs_1ut": round(att_db, 2),
            "detectable_above_1ut": detectable,
            "n_turns": n_turns,
            "coil_radius_mm": radius_m * 1000,
            "current_ma": current_a * 1000,
        })
    return rows


def sweep_capacity_vs_distance() -> List[dict]:
    """Shannon capacity at 500 Mbps target across distance (1 km to 1,000 km)."""
    rows: List[dict] = []
    f_hz = 900e6
    bw_hz = 20e6
    ptx_w = 0.2  # 23 dBm, typical smartphone cellular
    tx_gain_dbi = 0.0
    rx_gain_dbi = 0.0
    rx_sens_dbm = -100.0
    antenna_size_m = 0.1

    for d_km in (1, 5, 10, 50, 100, 200, 500, 750, 1000):
        p = LinkParams(
            distance_m=d_km * 1000.0, frequency_hz=f_hz, tx_power_w=ptx_w,
            tx_gain_dbi=tx_gain_dbi, rx_gain_dbi=rx_gain_dbi,
            rx_sensitivity_dbm=rx_sens_dbm, bandwidth_hz=bw_hz,
            antenna_size_m=antenna_size_m,
        )
        r = evaluate_link(p)
        req_tx = required_tx_power_for_capacity(p)
        rows.append({
            "distance_km": d_km,
            "frequency_mhz": f_hz / 1e6,
            "bandwidth_mhz": bw_hz / 1e6,
            "tx_power_w": ptx_w,
            "eirp_dbm": round(r.eirp_dbm, 2),
            "fspl_db": round(r.fspl_db, 1),
            "rx_power_dbm": round(r.rx_power_dbm, 2),
            "snr_db": round(r.snr_db, 2),
            "capacity_mbps": round(r.shannon_capacity_bps / 1e6, 4),
            "capacity_utilization_vs_500m": round(r.capacity_500m, 6),
            "prop_delay_ms": round(r.propagation_delay_ms, 3),
            "los_horizon_km": round(r.los_horizon_km, 2),
            "meets_capacity": r.meets_capacity,
            "required_tx_power_w_for_500m": round(req_tx, 4),
        })
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    out = {
        "constants": {
            "c_mps": C_MPS,
            "earth_radius_m": EARTH_RADIUS_M,
            "noise_temp_k": TEMP_K,
            "target_range_km": 1000.0,
            "target_capacity_bps": 500e6,
            "target_latency_max_ms": 50.0,
            "target_latency_goal_ms": 20.0,
        },
        "frequency_power_sweep_1000km": sweep_frequency_and_power(),
        "near_field_magnetic_decay": sweep_distance_near_field_magnetic(),
        "capacity_vs_distance": sweep_capacity_vs_distance(),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
