"""
hx241_500mbps_farfield.py
=========================
Far-field electromagnetic link-budget and channel-capacity analysis for the
exact HX-241 performance targets:

  * Direct range per hop:       >= 1,000 km (actual link, not network-assisted)
  * Throughput:                 ~500 Mbps sustained usable application data
  * One-way latency:            < 20 ms target, 50 ms maximum
  * Round-trip time:              distinguished from one-way
  * Multi-hop:                    A -> B -> C -> D, ~1,000 km hops

Mechanism: time-varying currents in internal smartphone conductors radiate
EM waves. A smartphone-scale conductor (~10 cm) is electrically small below
~3 GHz (d << lambda), so it is a poor radiator (low radiation resistance,
efficiency << 1). Received power follows Friis:
    Prx = Ptx * Gtx * Grx * (lambda / (4 * pi * d))^2
Capacity: Shannon-Hartley C = B log2(1 + SNR), SNR = Prx / (k T B).

This is the ONLY physical regime capable of reaching km-scale at all.
Near-field magnetic (1/d^3), water EM, acoustic, seismic, and body
conduction are modeled separately and are all far below km scale.

All constants are legitimate physical values; parameters are swept, NOT
hardcoded to force a desired outcome. Output is a NUMERICAL PREDICTION only
— not proof of physical operation on real hardware. No result here is
claimed as achieved.

Citations (physics):
- Friis transmission equation (free-space path loss): standard EM theory
- Shannon-Hartley theorem: C = B log2(1 + SNR), standard information theory
- Thermal noise: N = k T B, k = 1.380649e-23 J/K (exact SI)
- Near/far field boundary: d_far ~ 2 D^2 / lambda (Fraunhofer distance)
- Earth horizon: d ~ sqrt(2 R h) for antenna height h (two-horizon sum)
- Speed of light c = 299,792,458 m/s (exact SI)

Smartphone hardware limits (documented, not tuned):
- TX power max ~1 W (30 dBm, rarely sustained); typical cellular max 0.2 W (23 dBm)
- Antenna gain 0 dBi (omnidirectional, no phased array inside a pocket)
- Antenna characteristic size ~0.1 m (10 cm internal)
- Battery energy ~15 Wh (~4000 mAh at 3.7 V)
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
C_MPS = 299_792_458.0          # speed of light, m/s (exact SI)
MU0 = 4.0e-7 * math.pi         # vacuum permeability, H/m
EPS0 = 8.8541878128e-12        # vacuum permittivity, F/m
K_BOLTZMANN = 1.380649e-23     # Boltzmann constant, J/K (exact SI)
TEMP_K = 290.0                 # standard noise temperature, K
EARTH_RADIUS_M = 6_371_000.0   # mean Earth radius, m

# ---------------------------------------------------------------------------
# HX-241 performance targets (from mission, not tuned)
# ---------------------------------------------------------------------------
TARGET_RANGE_KM = 1_000.0
TARGET_CAPACITY_BPS = 500e6    # 500 Mbps usable application data
TARGET_LATENCY_GOAL_MS = 20.0  # one-way goal
TARGET_LATENCY_MAX_MS = 50.0   # one-way maximum

# ---------------------------------------------------------------------------
# Smartphone hardware limits (documented, not tuned)
# ---------------------------------------------------------------------------
PHONE_TX_POWER_MAX_W = 1.0     # 30 dBm absolute max (rarely sustained)
PHONE_TX_POWER_TYP_W = 0.2     # 23 dBm typical cellular max
PHONE_ANTENNA_GAIN_DBI = 0.0   # omnidirectional, no array in pocket
PHONE_ANTENNA_SIZE_M = 0.1     # 10 cm internal antenna scale
PHONE_BATTERY_WH = 15.0        # ~4000 mAh at 3.7 V


@dataclass
class LinkParams:
    distance_m: float
    frequency_hz: float
    tx_power_w: float
    tx_gain_dbi: float
    rx_gain_dbi: float
    rx_sensitivity_dbm: float
    bandwidth_hz: float
    antenna_size_m: float
    margin_db: float = 3.0


@dataclass
class LinkResult:
    distance_km: float
    frequency_mhz: float
    wavelength_m: float
    fspl_db: float
    far_field_boundary_m: float
    regime: str
    eirp_dbm: float
    path_loss_db: float
    rx_power_dbm: float
    snr_db: float
    noise_power_dbm: float
    shannon_capacity_bps: float
    capacity_utilization_vs_500m: float
    propagation_delay_ms: float
    rtt_ms: float
    los_horizon_km: float
    meets_range: bool
    meets_capacity: bool
    meets_latency_goal: bool
    meets_latency_max: bool
    all_targets_met: bool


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
    """Thermal noise power N = k T B, in dBm."""
    noise_w = K_BOLTZMANN * temp_k * bandwidth_hz
    return 10.0 * math.log10(noise_w) + 30.0


def earth_horizon_km(antenna_height_m: float) -> float:
    """Line-of-sight horizon: two-horizon sum sqrt(2 R h) each side."""
    d_single = math.sqrt(2.0 * EARTH_RADIUS_M * antenna_height_m)
    return 2.0 * d_single / 1000.0  # km


def evaluate_link(p: LinkParams) -> LinkResult:
    lam = wavelength(p.frequency_hz)
    fspl = fspl_db(p.distance_m, p.frequency_hz)
    d_ff = far_field_boundary(p.antenna_size_m, p.frequency_hz)
    regime = "near" if p.distance_m <= d_ff else "far"
    # At 1000 km the link is always far-field; FSPL is used as the optimistic
    # lower bound on loss in all cases.
    path_loss_db = fspl

    eirp_dbm = 10.0 * math.log10(p.tx_power_w) + 30.0 + p.tx_gain_dbi
    noise_dbm = thermal_noise_dbm(p.bandwidth_hz)
    rx_power_dbm = eirp_dbm + p.rx_gain_dbi - path_loss_db
    snr_db = rx_power_dbm - noise_dbm
    snr_linear = 10.0 ** (snr_db / 10.0)
    capacity = p.bandwidth_hz * math.log2(1.0 + snr_linear)

    delay_ms = p.distance_m / C_MPS * 1000.0
    rtt_ms = 2.0 * delay_ms
    los_km = earth_horizon_km(1.5)  # phone at ~1.5 m height

    rx_sens = p.rx_sensitivity_dbm
    meets_range = (p.distance_m <= TARGET_RANGE_KM * 1000.0) and \
        (rx_power_dbm >= rx_sens - p.margin_db)
    meets_capacity = capacity >= TARGET_CAPACITY_BPS
    meets_lat_goal = delay_ms <= TARGET_LATENCY_GOAL_MS
    meets_lat_max = delay_ms <= TARGET_LATENCY_MAX_MS
    all_met = meets_range and meets_capacity and meets_lat_max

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
        capacity_utilization_vs_500m=capacity / TARGET_CAPACITY_BPS,
        propagation_delay_ms=delay_ms,
        rtt_ms=rtt_ms,
        los_horizon_km=los_km,
        meets_range=meets_range,
        meets_capacity=meets_capacity,
        meets_latency_goal=meets_lat_goal,
        meets_latency_max=meets_lat_max,
        all_targets_met=all_met,
    )


def required_tx_power_for_capacity(p: LinkParams) -> float:
    """Minimum transmit power (W) for Shannon capacity >= 500 Mbps at the
    given distance, frequency, bandwidth, gains.

    Solves: B log2(1 + SNR) = 500e6  ->  SNR = 2^(500e6/B) - 1
    Then: Prx_dbm = N + SNR_db;  Ptx_dbm = Prx_dbm - Grx + FSPL
    """
    target = TARGET_CAPACITY_BPS
    snr_linear = 2.0 ** (target / p.bandwidth_hz) - 1.0
    snr_db = 10.0 * math.log10(snr_linear)
    noise_dbm = thermal_noise_dbm(p.bandwidth_hz)
    required_rx_dbm = noise_dbm + snr_db
    lam = wavelength(p.frequency_hz)
    fspl = 20.0 * math.log10(4.0 * math.pi * p.distance_m / lam)
    required_eirp_dbm = required_rx_dbm - p.rx_gain_dbi + fspl
    required_tx_w = 10.0 ** ((required_eirp_dbm - p.tx_gain_dbi - 30.0) / 10.0)
    return required_tx_w


def required_bandwidth_for_capacity_at_power(p: LinkParams) -> float:
    """Bisection on bandwidth B: minimum B (Hz) such that capacity >= 500 Mbps
    at fixed transmit power (1 W) and distance (1000 km)."""
    target = TARGET_CAPACITY_BPS

    def cap_at_bw(bw: float) -> float:
        p2 = LinkParams(
            distance_m=p.distance_m, frequency_hz=p.frequency_hz,
            tx_power_w=p.tx_power_w, tx_gain_dbi=p.tx_gain_dbi,
            rx_gain_dbi=p.rx_gain_dbi, rx_sensitivity_dbm=p.rx_sensitivity_dbm,
            bandwidth_hz=bw, antenna_size_m=p.antenna_size_m,
            margin_db=p.margin_db,
        )
        return evaluate_link(p2).shannon_capacity_bps

    lo, hi = 1.0, 1e13  # 1 Hz to 10 THz
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if cap_at_bw(mid) >= target:
            hi = mid
        else:
            lo = mid
    return hi


# ---------------------------------------------------------------------------
# Sweep drivers
# ---------------------------------------------------------------------------
def sweep_frequency_power_bandwidth_1000km() -> List[dict]:
    """Full sweep at d = 1,000 km: frequency x bandwidth x transmit power.
    Reports capacity, utilization vs 500 Mbps, required TX power, latency,
    LOS horizon, and all-targets-met flag."""
    rows: List[dict] = []
    d_m = TARGET_RANGE_KM * 1000.0  # 1,000 km
    bandwidths_hz = (1e6, 10e6, 20e6, 100e6, 1e9, 10e9)
    freqs_hz = (100e6, 450e6, 900e6, 1.8e9, 2.4e9, 5.8e9, 24e9)
    tx_powers_w = (0.001, 0.01, 0.1, PHONE_TX_POWER_TYP_W,
                   PHONE_TX_POWER_MAX_W, 10.0, 100.0)
    antenna_size_m = PHONE_ANTENNA_SIZE_M
    rx_gain_dbi = PHONE_ANTENNA_GAIN_DBI
    rx_sens_dbm = -100.0
    margin_db = 3.0

    for bw in bandwidths_hz:
        for f in freqs_hz:
            for ptx in tx_powers_w:
                p = LinkParams(
                    distance_m=d_m, frequency_hz=f, tx_power_w=ptx,
                    tx_gain_dbi=PHONE_ANTENNA_GAIN_DBI,
                    rx_gain_dbi=rx_gain_dbi,
                    rx_sensitivity_dbm=rx_sens_dbm, bandwidth_hz=bw,
                    antenna_size_m=antenna_size_m, margin_db=margin_db,
                )
                r = evaluate_link(p)
                req_tx = required_tx_power_for_capacity(p)
                rows.append({
                    "bandwidth_hz": bw,
                    "bandwidth_mhz": bw / 1e6,
                    "frequency_mhz": f / 1e6,
                    "tx_power_w": ptx,
                    "eirp_dbm": round(r.eirp_dbm, 2),
                    "fspl_db": round(r.fspl_db, 1),
                    "rx_power_dbm": round(r.rx_power_dbm, 2),
                    "noise_dbm": round(r.noise_power_dbm, 2),
                    "snr_db": round(r.snr_db, 2),
                    "capacity_mbps": round(r.shannon_capacity_bps / 1e6, 6),
                    "capacity_utilization_vs_500m": round(
                        r.capacity_utilization_vs_500m, 10),
                    "prop_delay_ms": round(r.propagation_delay_ms, 3),
                    "rtt_ms": round(r.rtt_ms, 3),
                    "los_horizon_km": round(r.los_horizon_km, 2),
                    "regime": r.regime,
                    "meets_range": r.meets_range,
                    "meets_capacity": r.meets_capacity,
                    "meets_latency_goal": r.meets_latency_goal,
                    "meets_latency_max": r.meets_latency_max,
                    "all_targets_met": r.all_targets_met,
                    "required_tx_power_for_500m_w": round(req_tx, 6),
                    "tx_power_gap_vs_phone_max": round(
                        req_tx / PHONE_TX_POWER_MAX_W, 6),
                })
    return rows


def sweep_capacity_vs_distance() -> List[dict]:
    """Shannon capacity vs distance (1 m to 1,000 km) for the typical
    smartphone configuration: 900 MHz, 20 MHz BW, 0.2 W, 0 dBi."""
    rows: List[dict] = []
    f_hz = 900e6
    bw_hz = 20e6
    ptx_w = PHONE_TX_POWER_TYP_W
    dists_km = (1e-3, 1e-2, 0.1, 1, 5, 10, 50, 100, 200, 500, 750, 1000)
    for d_km in dists_km:
        p = LinkParams(
            distance_m=d_km * 1000.0, frequency_hz=f_hz,
            tx_power_w=ptx_w, tx_gain_dbi=PHONE_ANTENNA_GAIN_DBI,
            rx_gain_dbi=PHONE_ANTENNA_GAIN_DBI,
            rx_sensitivity_dbm=-100.0, bandwidth_hz=bw_hz,
            antenna_size_m=PHONE_ANTENNA_SIZE_M,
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
            "capacity_mbps": round(r.shannon_capacity_bps / 1e6, 6),
            "capacity_utilization_vs_500m": round(
                r.capacity_utilization_vs_500m, 10),
            "prop_delay_ms": round(r.propagation_delay_ms, 3),
            "rtt_ms": round(r.rtt_ms, 3),
            "meets_capacity": r.meets_capacity,
            "required_tx_power_w_for_500m": round(req_tx, 6),
        })
    return rows


def max_range_for_500mbps(f_hz: float, bw_hz: float, tx_power_w: float,
                          d_lo_m: float = 1.0, d_hi_m: float = 5_000_000.0,
                          iters: int = 80) -> dict:
    """Bisection on distance: max range where Shannon capacity >= 500 Mbps."""

    def cap_at(d_m: float) -> float:
        p = LinkParams(distance_m=d_m, frequency_hz=f_hz,
                       tx_power_w=tx_power_w,
                       tx_gain_dbi=PHONE_ANTENNA_GAIN_DBI,
                       rx_gain_dbi=PHONE_ANTENNA_GAIN_DBI,
                       rx_sensitivity_dbm=-100.0, bandwidth_hz=bw_hz,
                       antenna_size_m=PHONE_ANTENNA_SIZE_M)
        return evaluate_link(p).shannon_capacity_bps

    cap_lo = cap_at(d_lo_m)
    if cap_lo < TARGET_CAPACITY_BPS:
        return {"max_range_km": None,
                "capacity_at_lo_mbps": cap_lo / 1e6,
                "note": "500 Mbps not met even at 1 m separation"}

    lo, hi = d_lo_m, d_hi_m
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        if cap_at(mid) >= TARGET_CAPACITY_BPS:
            lo = mid
        else:
            hi = mid
    max_range_m = lo
    return {
        "max_range_km": max_range_m / 1000.0,
        "capacity_at_max_mbps": cap_at(max_range_m) / 1e6,
        "target_mbps": TARGET_CAPACITY_BPS / 1e6,
        "frequency_mhz": f_hz / 1e6,
        "bandwidth_mhz": bw_hz / 1e6,
        "tx_power_w": tx_power_w,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    out = {
        "constants": {
            "c_mps": C_MPS,
            "k_boltzmann": K_BOLTZMANN,
            "temp_k": TEMP_K,
            "earth_radius_m": EARTH_RADIUS_M,
        },
        "targets": {
            "range_km": TARGET_RANGE_KM,
            "capacity_bps": TARGET_CAPACITY_BPS,
            "latency_goal_ms": TARGET_LATENCY_GOAL_MS,
            "latency_max_ms": TARGET_LATENCY_MAX_MS,
        },
        "phone_limits": {
            "tx_power_max_w": PHONE_TX_POWER_MAX_W,
            "tx_power_typ_w": PHONE_TX_POWER_TYP_W,
            "antenna_gain_dbi": PHONE_ANTENNA_GAIN_DBI,
            "antenna_size_m": PHONE_ANTENNA_SIZE_M,
            "battery_wh": PHONE_BATTERY_WH,
        },
        "earth_curvature": {
            "phone_height_m": 1.5,
            "los_horizon_km": round(earth_horizon_km(1.5), 2),
            "los_possible_at_1000km": False,
        },
        "sweep_1000km": sweep_frequency_power_bandwidth_1000km(),
        "capacity_vs_distance": sweep_capacity_vs_distance(),
        "max_range_500mbps": [
            max_range_for_500mbps(f, bw, ptx)
            for f in (450e6, 900e6, 1.8e9, 2.4e9)
            for bw in (1e6, 10e6, 20e6, 100e6, 1e9)
            for ptx in (PHONE_TX_POWER_TYP_W, PHONE_TX_POWER_MAX_W, 10.0)
        ],
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
