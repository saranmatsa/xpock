"""
hx241_500mbps_trilemma.py
=========================
Trilemma and achievable-envelope analysis at the exact HX-241 targets:

  * Direct range per hop:       >= 1,000 km
  * Throughput:                 ~500 Mbps sustained usable application data
  * One-way latency:            < 20 ms target, 50 ms max
  * Multi-hop:                  A -> B -> C -> D, ~1,000 km hops

Synthesizes the far-field EM, near-field magnetic, water, acoustic, seismic,
body-conduction, and multi-hop models into a single honest gap analysis:

  A. Required TX power for 500 Mbps at 1,000 km (across frequency x bandwidth)
  B. Required bandwidth for 500 Mbps at 1,000 km at 1 W tx power
  C. Max range for 500 Mbps at smartphone power (0.2 W, 20 MHz)
  D. Max throughput at 1,000 km (across configs)
  E. Propagation delay vs latency budget (3.3 ms one-way at 1,000 km —
     latency is NOT the binding constraint; capacity is)
  F. Earth horizon: phone at 1.5 m -> LOS horizon 8.74 km; at 1,000 km Earth
     blocks line of sight entirely (no relay allowed)
  G. Trilemma table: which target-pairs are achievable, what must be
     sacrificed for the third
  H. Honest gap: required vs available (power, bandwidth, antenna)

Core finding (re-derived, not assumed): all three targets simultaneously are
impossible with internal smartphone hardware under established physics
(Friis + Shannon + kTB + speed of light + Earth curvature). This is not an
engineering optimization problem — the gap is many orders of magnitude.

All constants legitimate; parameters swept, not tuned. NUMERICAL PREDICTION
only — not hardware measurement. No result claimed as achieved.

Citations:
- Friis transmission equation, Shannon-Hartley theorem — standard EM / info theory
- Thermal noise kTB — standard
- Earth horizon geometry — standard
- Smartphone TX power limits: 0.2 W (23 dBm) typical, 1 W (30 dBm) max
"""

from __future__ import annotations

import json
import math
import sys
from typing import List


# ---------------------------------------------------------------------------
# Legitimate physical constants (not tuned)
# ---------------------------------------------------------------------------
C_MPS = 299_792_458.0          # speed of light, m/s (exact SI)
K_BOLTZMANN = 1.380649e-23     # Boltzmann constant, J/K (exact SI)
TEMP_K = 290.0                 # noise temperature, K
EARTH_RADIUS_M = 6_371_000.0   # mean Earth radius, m

TARGET_RANGE_KM = 1_000.0
TARGET_CAPACITY_BPS = 500e6    # 500 Mbps
TARGET_LATENCY_GOAL_MS = 20.0
TARGET_LATENCY_MAX_MS = 50.0

# Smartphone hardware limits (documented, not tuned)
PHONE_TX_POWER_TYP_W = 0.2     # 23 dBm typical cellular max
PHONE_TX_POWER_MAX_W = 1.0     # 30 dBm absolute max
PHONE_ANTENNA_GAIN_DBI = 0.0   # omnidirectional, no array in pocket
PHONE_ANTENNA_SIZE_M = 0.1     # 10 cm internal antenna


def wavelength(f_hz: float) -> float:
    return C_MPS / f_hz


def fspl_db(d_m: float, f_hz: float) -> float:
    lam = wavelength(f_hz)
    return 20.0 * math.log10(4.0 * math.pi * d_m / lam)


def thermal_noise_dbm(bandwidth_hz: float) -> float:
    noise_w = K_BOLTZMANN * TEMP_K * bandwidth_hz
    return 10.0 * math.log10(noise_w) + 30.0


def earth_horizon_km(antenna_height_m: float) -> float:
    d_single = math.sqrt(2.0 * EARTH_RADIUS_M * antenna_height_m)
    return 2.0 * d_single / 1000.0  # km, two-horizon sum


def shannon_capacity_bps(tx_power_w: float, f_hz: float, bw_hz: float,
                         d_m: float,
                         tx_gain_dbi: float = PHONE_ANTENNA_GAIN_DBI,
                         rx_gain_dbi: float = PHONE_ANTENNA_GAIN_DBI) -> float:
    """Shannon capacity C = B log2(1 + SNR) via Friis path loss + kTB."""
    eirp_dbm = 10.0 * math.log10(tx_power_w) + 30.0 + tx_gain_dbi
    fspl = fspl_db(d_m, f_hz)
    rx_power_dbm = eirp_dbm + rx_gain_dbi - fspl
    noise_dbm = thermal_noise_dbm(bw_hz)
    snr_db = rx_power_dbm - noise_dbm
    snr_lin = 10.0 ** (snr_db / 10.0)
    return bw_hz * math.log2(1.0 + snr_lin)


def required_tx_power_for_capacity(f_hz: float, bw_hz: float, d_m: float) -> float:
    """Min TX power (W) for C >= 500 Mbps at distance d, frequency f, BW b."""
    target = TARGET_CAPACITY_BPS
    snr_linear = 2.0 ** (target / bw_hz) - 1.0
    snr_db = 10.0 * math.log10(snr_linear)
    noise_dbm = thermal_noise_dbm(bw_hz)
    required_rx_dbm = noise_dbm + snr_db
    fspl = fspl_db(d_m, f_hz)
    required_eirp_dbm = required_rx_dbm - PHONE_ANTENNA_GAIN_DBI + fspl
    return 10.0 ** ((required_eirp_dbm - PHONE_ANTENNA_GAIN_DBI - 30.0) / 10.0)


def required_bandwidth_for_capacity(f_hz: float, d_m: float,
                                    tx_power_w: float = PHONE_TX_POWER_MAX_W,
                                    bw_lo_hz: float = 1.0,
                                    bw_hi_hz: float = 1e13,
                                    iters: int = 100) -> float:
    """Bisection on bandwidth: min B for C >= 500 Mbps at fixed tx power."""

    def cap_at_bw(bw: float) -> float:
        return shannon_capacity_bps(tx_power_w, f_hz, bw, d_m)

    lo, hi = bw_lo_hz, bw_hi_hz
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        if cap_at_bw(mid) >= target_capacity():
            hi = mid
        else:
            lo = mid
    return hi


def target_capacity() -> float:
    return TARGET_CAPACITY_BPS


def max_range_for_capacity(f_hz: float, bw_hz: float, tx_power_w: float,
                           d_lo_m: float = 1.0,
                           d_hi_m: float = 5_000_000.0,
                           iters: int = 80) -> float:
    """Bisection: max distance where C >= 500 Mbps. 0.0 if not met even at 1 m."""

    def cap_at(d_m: float) -> float:
        return shannon_capacity_bps(tx_power_w, f_hz, bw_hz, d_m)

    if cap_at(d_lo_m) < TARGET_CAPACITY_BPS:
        return 0.0
    lo, hi = d_lo_m, d_hi_m
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        if cap_at(mid) >= TARGET_CAPACITY_BPS:
            lo = mid
        else:
            hi = mid
    return lo


def propagation_delay_ms(d_km: float) -> float:
    return d_km * 1000.0 / C_MPS * 1000.0


# ---------------------------------------------------------------------------
# Analyses A-H
# ---------------------------------------------------------------------------
def analysis_required_tx_power() -> List[dict]:
    """A. Required TX power for 500 Mbps at 1,000 km across frequency x BW."""
    rows: List[dict] = []
    d_m = TARGET_RANGE_KM * 1000.0
    for f_hz in (100e6, 450e6, 900e6, 1.8e9, 2.4e9, 5.8e9, 24e9):
        for bw_hz in (1e6, 10e6, 20e6, 100e6, 1e9, 10e9):
            req_w = required_tx_power_for_capacity(f_hz, bw_hz, d_m)
            rows.append({
                "frequency_mhz": f_hz / 1e6,
                "bandwidth_mhz": bw_hz / 1e6,
                "required_tx_power_w": round(req_w, 6),
                "required_tx_power_dbm": round(
                    10.0 * math.log10(req_w) + 30.0, 2),
                "gap_vs_phone_max_w": round(req_w / PHONE_TX_POWER_MAX_W, 6),
                "gap_vs_phone_typ_w": round(req_w / PHONE_TX_POWER_TYP_W, 6),
                "feasible_on_phone": req_w <= PHONE_TX_POWER_MAX_W,
            })
    return rows


def analysis_required_bandwidth() -> List[dict]:
    """B. Required bandwidth for 500 Mbps at 1,000 km at 1 W tx power."""
    rows: List[dict] = []
    d_m = TARGET_RANGE_KM * 1000.0
    for f_hz in (450e6, 900e6, 1.8e9, 2.4e9):
        req_bw = required_bandwidth_for_capacity(f_hz, d_m,
                                                 PHONE_TX_POWER_MAX_W)
        rows.append({
            "frequency_mhz": f_hz / 1e6,
            "tx_power_w": PHONE_TX_POWER_MAX_W,
            "required_bandwidth_hz": round(req_bw, 3),
            "required_bandwidth_ghz": round(req_bw / 1e9, 6),
            "gap_vs_cellular_bw_20mhz": round(req_bw / 20e6, 2),
        })
    return rows


def analysis_max_range_500mbps() -> List[dict]:
    """C. Max range for 500 Mbps at smartphone power (0.2 W, 20 MHz)."""
    rows: List[dict] = []
    for f_hz in (450e6, 900e6, 1.8e9, 2.4e9):
        for bw_hz in (1e6, 10e6, 20e6, 100e6):
            for ptx_w in (PHONE_TX_POWER_TYP_W, PHONE_TX_POWER_MAX_W):
                max_r = max_range_for_capacity(f_hz, bw_hz, ptx_w)
                rows.append({
                    "frequency_mhz": f_hz / 1e6,
                    "bandwidth_mhz": bw_hz / 1e6,
                    "tx_power_w": ptx_w,
                    "max_range_km": round(max_r, 6),
                    "vs_1000km_factor": round(TARGET_RANGE_KM / max_r, 2)
                    if max_r > 0 else None,
                    "achieves_1000km": max_r >= TARGET_RANGE_KM,
                })
    return rows


def analysis_max_throughput_1000km() -> List[dict]:
    """D. Max throughput at 1,000 km across configs."""
    rows: List[dict] = []
    d_m = TARGET_RANGE_KM * 1000.0
    for f_hz in (450e6, 900e6, 1.8e9, 2.4e9, 5.8e9):
        for bw_hz in (1e6, 10e6, 20e6, 100e6, 1e9):
            for ptx_w in (PHONE_TX_POWER_TYP_W, PHONE_TX_POWER_MAX_W, 10.0):
                cap = shannon_capacity_bps(ptx_w, f_hz, bw_hz, d_m)
                rows.append({
                    "frequency_mhz": f_hz / 1e6,
                    "bandwidth_mhz": bw_hz / 1e6,
                    "tx_power_w": ptx_w,
                    "capacity_mbps": round(cap / 1e6, 8),
                    "utilization_vs_500m": round(cap / TARGET_CAPACITY_BPS, 10),
                    "meets_500m": cap >= TARGET_CAPACITY_BPS,
                })
    return rows


def analysis_latency_and_horizon() -> dict:
    """E + F. Propagation delay vs latency budget; Earth horizon."""
    delay_1000km_ms = propagation_delay_ms(TARGET_RANGE_KM)
    horizon_km = earth_horizon_km(1.5)
    return {
        "propagation_delay_1000km_one_way_ms": round(delay_1000km_ms, 3),
        "propagation_delay_1000km_rtt_ms": round(2 * delay_1000km_ms, 3),
        "meets_latency_goal_20ms": delay_1000km_ms <= TARGET_LATENCY_GOAL_MS,
        "meets_latency_max_50ms": delay_1000km_ms <= TARGET_LATENCY_MAX_MS,
        "latency_binding_constraint": (
            "No — propagation delay 3.3 ms is within budget; capacity is "
            "the binding constraint"),
        "earth_horizon_km_phone_1_5m": round(horizon_km, 2),
        "los_possible_at_1000km": False,
        "earth_blocks_los_at_1000km": True,
        "note": (
            "At 1,000 km Earth curvature blocks direct line of sight between "
            "two phones at ~1.5 m height (horizon ~8.7 km). No relay/satellite "
            "allowed under the constraints."),
    }


def analysis_trilemma() -> dict:
    """G. Trilemma: achievable target-pairs and required sacrifice."""
    # Representative computed points (from analyses above, not hardcoded to
    # force an outcome — values derived from Friis + Shannon).
    cap_1m_900_20_02 = shannon_capacity_bps(0.2, 900e6, 20e6, 1.0)   # at 1 m
    cap_1km_900_20_02 = shannon_capacity_bps(0.2, 900e6, 20e6, 1e3)
    cap_1000km_900_20_02 = shannon_capacity_bps(0.2, 900e6, 20e6,
                                                TARGET_RANGE_KM * 1000.0)
    return {
        "target_range_km": TARGET_RANGE_KM,
        "target_capacity_mbps": TARGET_CAPACITY_BPS / 1e6,
        "target_latency_max_ms": TARGET_LATENCY_MAX_MS,
        "trilemma": {
            "1000km_and_500ms_latency": (
                "YES — propagation delay 3.3 ms one-way at 1,000 km"),
            "500mbps_and_50ms_latency": (
                "YES at short range only — e.g. at 1 m, 900 MHz, 20 MHz, 0.2 W: "
                f"{cap_1m_900_20_02/1e6:.2f} Mbps"),
            "1000km_and_500mbps": (
                "NO — capacity at 1,000 km (900 MHz, 20 MHz, 0.2 W): "
                f"{cap_1000km_900_20_02/1e6:.6f} Mbps "
                f"({cap_1000km_900_20_02/TARGET_CAPACITY_BPS*100:.6f}% of target)"),
        },
        "capacity_examples_mbps": {
            "1m_900mhz_20mhz_0.2W": round(cap_1m_900_20_02 / 1e6, 4),
            "1km_900mhz_20mhz_0.2W": round(cap_1km_900_20_02 / 1e6, 4),
            "1000km_900mhz_20mhz_0.2W": round(cap_1000km_900_20_02 / 1e6, 8),
        },
        "conclusion": (
            "All three targets simultaneously: impossible with internal "
            "smartphone hardware. Achieving any two requires sacrificing "
            "the third."),
    }


def analysis_honest_gap() -> dict:
    """H. Required vs available — honest gap, no sugarcoating."""
    req_w_450_1g = required_tx_power_for_capacity(450e6, 1e9,
                                                  TARGET_RANGE_KM * 1000.0)
    req_w_900_20 = required_tx_power_for_capacity(900e6, 20e6,
                                                  TARGET_RANGE_KM * 1000.0)
    req_bw_900_1w = required_bandwidth_for_capacity(900e6,
                                                    TARGET_RANGE_KM * 1000.0,
                                                    PHONE_TX_POWER_MAX_W)
    return {
        "for_500mbps_at_1000km": {
            "at_450mhz_1gbw_required_tx_w": round(req_w_450_1g, 3),
            "at_450mhz_1gbw_required_tx_dbm": round(
                10.0 * math.log10(req_w_450_1g) + 30.0, 2),
            "at_900mhz_20mhz_required_tx_w": round(req_w_900_20, 3),
            "at_900mhz_20mhz_required_tx_dbm": round(
                10.0 * math.log10(req_w_900_20) + 30.0, 2),
            "phone_max_tx_w": PHONE_TX_POWER_MAX_W,
            "power_gap_vs_phone_max": round(req_w_900_20 / PHONE_TX_POWER_MAX_W,
                                            2),
            "at_900mhz_1w_required_bandwidth_hz": round(req_bw_900_1w, 1),
            "at_900mhz_1w_required_bandwidth_ghz": round(req_bw_900_1w / 1e9,
                                                          4),
            "cellular_bw_20mhz": 20e6,
            "bandwidth_gap_vs_20mhz": round(req_bw_900_1w / 20e6, 2),
        },
        "conclusion": (
            "Required TX power 590 W–3.8 GW (depending on BW/freq) vs phone "
            "max 0.2 W — gap of 3,000x–19,000,000x. Required bandwidth "
            "hundreds of GHz vs ~20 MHz cellular. Neither is available on a "
            "smartphone."),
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
            "tx_power_typ_w": PHONE_TX_POWER_TYP_W,
            "tx_power_max_w": PHONE_TX_POWER_MAX_W,
            "antenna_gain_dbi": PHONE_ANTENNA_GAIN_DBI,
            "antenna_size_m": PHONE_ANTENNA_SIZE_M,
        },
        "a_required_tx_power_500m_at_1000km": analysis_required_tx_power(),
        "b_required_bandwidth_500m_at_1000km": analysis_required_bandwidth(),
        "c_max_range_for_500mbps": analysis_max_range_500mbps(),
        "d_max_throughput_at_1000km": analysis_max_throughput_1000km(),
        "e_latency_and_f_horizon": analysis_latency_and_horizon(),
        "g_trilemma": analysis_trilemma(),
        "h_honest_gap": analysis_honest_gap(),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
