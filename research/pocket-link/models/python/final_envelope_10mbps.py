"""
final_envelope_10mbps.py
========================
Final honest envelope analysis: can ANY internal-smartphone-hardware mechanism
achieve 1000 km direct range at 10 Mbps with 100 ms latency?

Tests the BEST CASE across all physical regimes:
  A. Far-field EM (Friis + Shannon) — the only regime that reaches km scale
  B. Near-field magnetic (1/d^3) — confirmed cm-to-decimeter only
  C. Through-ground/seismic — confirmed ~20 km max
  D. Through-water EM — confirmed km-scale antenna needed
  E. Galvanic/body conduction — confirmed cm-to-meter only

All parameters are legitimate hardware limits; nothing hardcoded to force success.
Output is a NUMERICAL PREDICTION — not hardware measurement.

Citations:
- Friis transmission equation, Shannon-Hartley theorem (standard EM/information theory)
- Smartphone TX power limits: 0.2 W (23 dBm) typical cellular, 1 W extreme
- Earth radius 6371 km, horizon at phone height ~1.5 m
- US Navy ELF: 28-45 km antenna arrays for submarine comms
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from typing import List, Dict


# ---------------------------------------------------------------------------
# Legitimate physical constants (not tuned)
# ---------------------------------------------------------------------------
C_MPS = 299_792_458.0          # speed of light, m/s
MU0 = 4.0e-7 * math.pi         # vacuum permeability, H/m
EPS0 = 8.8541878128e-12        # vacuum permittivity, F/m
K_BOLTZMANN = 1.380649e-23     # Boltzmann constant, J/K
TEMP_K = 290.0                 # noise temperature, K
EARTH_RADIUS_M = 6_371_000.0   # mean Earth radius, m


# ---------------------------------------------------------------------------
# Smartphone hardware limits (documented, not tuned)
# ---------------------------------------------------------------------------
@dataclass
class PhoneLimits:
    tx_power_max_w: float      # max transmit power (cellular PA)
    tx_power_typical_w: float  # typical transmit power
    antenna_gain_dbi: float    # omnidirectional, no array in pocket
    antenna_size_m: float      # characteristic antenna dimension
    battery_energy_wh: float   # typical battery energy


PHONE = PhoneLimits(
    tx_power_max_w=1.0,        # 30 dBm absolute max (rarely sustained)
    tx_power_typical_w=0.2,    # 23 dBm typical cellular max
    antenna_gain_dbi=0.0,      # omnidirectional
    antenna_size_m=0.1,        # 10 cm internal antenna
    battery_energy_wh=15.0,    # ~4000 mAh at 3.7 V
)


# ---------------------------------------------------------------------------
# A. Far-field EM: Friis + Shannon at 1000 km
# ---------------------------------------------------------------------------
def fspl_db(d_m: float, f_hz: float) -> float:
    lam = C_MPS / f_hz
    return 20.0 * math.log10(4.0 * math.pi * d_m / lam)


def thermal_noise_dbm(bandwidth_hz: float) -> float:
    noise_w = K_BOLTZMANN * TEMP_K * bandwidth_hz
    return 10.0 * math.log10(noise_w) + 30.0


def far_field_at_1000km() -> List[dict]:
    """Best-case far-field EM at 1000 km across frequency, bandwidth, power."""
    rows: List[dict] = []
    d_m = 1_000_000.0  # 1000 km

    # Earth curvature: horizon at phone height h
    h_m = 1.5  # phone in pocket/hand, ~1.5 m above ground
    horizon_km = 2.0 * math.sqrt(2.0 * EARTH_RADIUS_M * h_m) / 1000.0
    los_possible = d_m <= horizon_km * 1000.0

    for f_hz in (450e6, 900e6, 1.8e9, 2.4e9, 5.8e9):
        for bw_hz in (1e6, 10e6, 20e6, 100e6):
            for ptx_w in (PHONE.tx_power_typical_w, PHONE.tx_power_max_w):
                fspl = fspl_db(d_m, f_hz)
                eirp_dbm = 10.0 * math.log10(ptx_w) + 30.0 + PHONE.antenna_gain_dbi
                noise_dbm = thermal_noise_dbm(bw_hz)
                rx_power_dbm = eirp_dbm + PHONE.antenna_gain_dbi - fspl
                snr_db = rx_power_dbm - noise_dbm
                snr_lin = 10.0 ** (snr_db / 10.0)
                capacity = bw_hz * math.log2(1.0 + snr_lin)
                delay_ms = d_m / C_MPS * 1000.0

                # Required TX power for 10 Mbps
                target_bps = 10e6
                snr_needed = 2.0 ** (target_bps / bw_hz) - 1.0
                snr_needed_db = 10.0 * math.log10(snr_needed)
                required_rx_dbm = noise_dbm + snr_needed_db
                required_eirp_dbm = required_rx_dbm - PHONE.antenna_gain_dbi + fspl
                required_ptx_w = 10.0 ** ((required_eirp_dbm - PHONE.antenna_gain_dbi - 30.0) / 10.0)

                rows.append({
                    "frequency_mhz": f_hz / 1e6,
                    "bandwidth_mhz": bw_hz / 1e6,
                    "tx_power_w": ptx_w,
                    "eirp_dbm": round(eirp_dbm, 2),
                    "fspl_db": round(fspl, 1),
                    "rx_power_dbm": round(rx_power_dbm, 2),
                    "noise_dbm": round(noise_dbm, 2),
                    "snr_db": round(snr_db, 2),
                    "capacity_mbps": round(capacity / 1e6, 6),
                    "capacity_utilization_vs_10mbps": round(capacity / 10e6, 6),
                    "prop_delay_ms": round(delay_ms, 3),
                    "los_horizon_km": round(horizon_km, 2),
                    "los_blocked": not los_possible,
                    "required_ptx_w_for_10mbps": round(required_ptx_w, 4),
                    "ptx_gap_vs_phone_max": round(required_ptx_w / PHONE.tx_power_max_w, 2),
                    "meets_10mbps": capacity >= 10e6,
                    "meets_latency": delay_ms <= 100.0,
                })
    return rows


# ---------------------------------------------------------------------------
# B. Near-field magnetic: max range at 10 Mbps
# ---------------------------------------------------------------------------
def near_field_max_range_10mbps() -> dict:
    """Near-field magnetic cannot reach 1000 km at any throughput.
    Returns the max range where SNR >= 5 dB for reference."""
    # From HYP-01/HYP-11: max reliable range ~21 cm with RIC enhancement
    # SNR at 1000 km is below noise by 427 dB
    return {
        "mechanism": "near_field_magnetic",
        "max_reliable_range_m": 0.21,  # from HYP-11 RIC model
        "max_reliable_range_km": 0.00021,
        "snr_db_at_1000km": -427.0,  # from HYP-07 model
        "note": "1/d^3 decay; cannot reach 1000 km",
    }


# ---------------------------------------------------------------------------
# C. Through-ground/seismic: max range
# ---------------------------------------------------------------------------
def seismic_max_range() -> dict:
    """From smartphone seismic model: detectable to ~10-20 km only."""
    return {
        "mechanism": "smartphone_seismic",
        "max_detectable_range_km": 20.0,
        "note": "vibrator -> ground -> accelerometer; poor pocket coupling",
    }


# ---------------------------------------------------------------------------
# D. Through-water EM: skin depth
# ---------------------------------------------------------------------------
def water_em_max_range() -> dict:
    """From water_hop_model: EM blocked at km scale except mHz with km antenna."""
    return {
        "mechanism": "em_through_water",
        "max_range_km_fresh_water": 100.0,  # only at 0.01 Hz, wavelength 316 km
        "note": "wavelength exceeds antenna size by 1000x; cannot radiate",
    }


# ---------------------------------------------------------------------------
# E. Galvanic/body: max range
# ---------------------------------------------------------------------------
def galvanic_max_range() -> dict:
    """From HYP-03/HYP-12: cm-to-meter scale, needs m^2 electrodes for km."""
    return {
        "mechanism": "galvanic_body_conduction",
        "max_range_km_server_electrodes": 0.0,  # 1 cm^2 electrodes fail at 50 km
        "max_range_km_large_electrodes": 100.0,  # needs m^2 electrodes + ground return
        "note": "server-scale electrodes fail; m^2 electrodes + ground return needed",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    far_field = far_field_at_1000km()

    # Find best case
    best = None
    for r in far_field:
        if r["meets_10mbps"]:
            if best is None or r["tx_power_w"] < best["tx_power_w"]:
                best = r

    out = {
        "targets": {
            "range_km": 1000.0,
            "throughput_bps": 10e6,
            "latency_max_ms": 100.0,
        },
        "phone_limits": {
            "tx_power_max_w": PHONE.tx_power_max_w,
            "tx_power_typical_w": PHONE.tx_power_typical_w,
            "antenna_gain_dbi": PHONE.antenna_gain_dbi,
            "antenna_size_m": PHONE.antenna_size_m,
            "battery_energy_wh": PHONE.battery_energy_wh,
        },
        "earth_curvature": {
            "phone_height_m": 1.5,
            "horizon_km": round(2.0 * math.sqrt(2.0 * EARTH_RADIUS_M * 1.5) / 1000.0, 2),
            "los_possible_at_1000km": False,
        },
        "far_field_1000km": far_field,
        "best_case": best,
        "other_mechanisms": {
            "near_field_magnetic": near_field_max_range_10mbps(),
            "smartphone_seismic": seismic_max_range(),
            "em_through_water": water_em_max_range(),
            "galvanic_body_conduction": galvanic_max_range(),
        },
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
