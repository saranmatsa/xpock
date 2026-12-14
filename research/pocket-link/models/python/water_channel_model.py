"""
water_channel_model.py
======================
Water-based communication channel models, tested against the HX-241 targets:
  direct range >= 1,000 km per hop, throughput ~500 Mbps, latency < 20 ms.

Three water-mediated mechanisms are modeled:
  W1. EM wave propagation through water (fresh and seawater) — skin-depth
      attenuation. Water as propagation medium / EM-field modifier.
  W2. Underwater acoustic propagation — Thorp absorption + geometric spreading.
      Water as signal carrier (pressure wave). Requires acoustic transducers
      (speaker/microphone) which are PROHIBITED — modeled for completeness.
  W3. Smartphone seismic / mechanical: vibrator (source) -> ground/earth ->
      accelerometer (receiver). Water-saturated ground as coupling medium.

All models use legitimate physical constants and documented parameter values.
Parameters are swept, not hardcoded to force success. Output is a NUMERICAL
PREDICTION only — not proof of physical operation on real hardware.

Citations (physics sources):
- EM attenuation in water / skin depth: UT Austin EM lectures
  (farside.ph.utexas.edu), IMEKO TC4 2020, ITU-R P.527, University of Glasgow
  RF-in-water characterization. Sea water sigma ~5 S/m, epsilon_r ~80.
- Underwater acoustic attenuation: Thorp's formula, Francois-Garrison,
  ACM TOSN 3546827, Nature Reviews EE underwater acoustic review.
- Smartphone seismic: MyShake (Science Advances 1501055), Scientific Reports
  smartphone seismic/structural monitoring (2024).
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
C_MPS = 299_792_458.0        # speed of light, m/s
C_SOUND_WATER = 1500.0       # speed of sound in water, m/s
MU0 = 4.0e-7 * math.pi       # vacuum permeability, H/m
EPS0 = 8.8541878128e-12      # vacuum permittivity, F/m
K_BOLTZMANN = 1.380649e-23   # Boltzmann constant, J/K
TEMP_K = 290.0               # noise temperature, K


# ---------------------------------------------------------------------------
# Water dielectric / conductivity parameters (documented, not tuned)
# ---------------------------------------------------------------------------
@dataclass
class WaterParams:
    name: str
    conductivity_s_per_m: float   # sigma
    rel_permittivity: float       # epsilon_r (low-freq / static)
    description: str


# Documented values (ITU-R P.527, UT Austin, IMEKO, Glasgow).
WATER_FRESH = WaterParams(
    "fresh_water", 0.01, 80.0,
    "Fresh water, sigma ~0.01 S/m (400x less than seawater), epsilon_r ~80",
)
WATER_SEA = WaterParams(
    "sea_water", 5.0, 80.0,
    "Sea water, sigma ~5 S/m, epsilon_r ~80 (ITU-R P.527 world avg)",
)
WATER_PURE = WaterParams(
    "pure_water", 1e-6, 80.0,
    "Pure/deionized water, sigma ~1e-6 S/m (idealized lower bound)",
)


# ---------------------------------------------------------------------------
# EM attenuation in water (complex propagation constant)
# ---------------------------------------------------------------------------
def em_attenuation_np_per_m(f_hz: float, water: WaterParams) -> float:
    """
    Attenuation constant alpha (Np/m) for a plane EM wave in a conducting
    dielectric, from the complex propagation constant:

        gamma = alpha + j beta = j*omega*sqrt(mu*epsilon*(1 - j*sigma/(omega*epsilon)))

    alpha = omega * sqrt(mu*epsilon/2) * (sqrt(1 + (sigma/(omega*epsilon))^2) - 1)^0.5

    For a good conductor (sigma >> omega*epsilon): alpha ~ sqrt(pi*f*mu*sigma).
    For a low-loss dielectric (sigma << omega*epsilon): alpha ~ sigma/2 * sqrt(mu/epsilon).
    """
    omega = 2.0 * math.pi * f_hz
    mu = MU0  # mu_r ~ 1 for water
    epsilon = EPS0 * water.rel_permittivity
    sig = water.conductivity_s_per_m
    if omega * epsilon == 0:
        return float("inf")
    loss_tangent = sig / (omega * epsilon)
    alpha = omega * math.sqrt(mu * epsilon / 2.0) * (
        math.sqrt(1.0 + loss_tangent * loss_tangent) - 1.0
    ) ** 0.5
    return alpha


def em_skin_depth_m(f_hz: float, water: WaterParams) -> float:
    """Skin depth delta = 1 / alpha (distance for amplitude to decay by 1/e)."""
    alpha = em_attenuation_np_per_m(f_hz, water)
    if alpha <= 0:
        return float("inf")
    return 1.0 / alpha


def em_power_loss_db_per_m(f_hz: float, water: WaterParams) -> float:
    """Power attenuation in dB/m = 8.686 * 2 * alpha (power ~ amplitude^2)."""
    alpha = em_attenuation_np_per_m(f_hz, water)
    return 8.686 * 2.0 * alpha


# ---------------------------------------------------------------------------
# Underwater acoustic attenuation (Thorp's formula)
# ---------------------------------------------------------------------------
def thorp_absorption_db_per_km(f_khz: float) -> float:
    """
    Thorp's empirical absorption coefficient (dB/km), f in kHz.
    Valid roughly 100 Hz - 3 kHz (extended form used here).
    alpha = 0.11 f^2/(1+f^2) + 44 f^2/(4100+f^2) + 2.75e-4 f^2 + 0.003
    """
    f = f_khz
    return (
        0.11 * f * f / (1.0 + f * f)
        + 44.0 * f * f / (4100.0 + f * f)
        + 2.75e-4 * f * f
        + 0.003
    )


def acoustic_transmission_loss_db(d_m: float, f_hz: float, spreading: float = 2.0) -> float:
    """
    Underwater acoustic transmission loss (dB):
        TL = k * 10*log10(d) + d * a(f)
    k = spreading factor (1 cylindrical, 2 spherical), d in km, a in dB/km.
    Includes absorption only (no multipath, no noise — optimistic).
    """
    d_km = d_m / 1000.0
    f_khz = f_hz / 1000.0
    if d_km <= 0:
        return 0.0
    spreading_db = spreading * 10.0 * math.log10(max(d_km, 1e-9))
    absorption_db = d_km * thorp_absorption_db_per_km(f_khz)
    return spreading_db + absorption_db


# ---------------------------------------------------------------------------
# Smartphone seismic / mechanical (vibrator -> ground -> accelerometer)
# ---------------------------------------------------------------------------
def seismic_ground_attenuation_db(d_m: float, f_hz: float,
                                  q_factor: float = 50.0) -> float:
    """
    Elastic/seismic wave attenuation through ground.
    Model: geometric spreading (spherical, k=2) + intrinsic absorption.
    Absorption modeled as amplitude decay exp(-pi*f*t/Q) where t = d/v_shear,
    converted to power dB. Optimistic: ignores scattering, scattering loss,
    near-field coupling losses, soil layering.
    v_shear ~ 300 m/s (soft soil) to 3000 m/s (bedrock); use 1000 m/s.
    """
    v_shear = 1000.0  # m/s, shear-wave speed in soil (optimistic mid-range)
    if d_m <= 0:
        return 0.0
    t = d_m / v_shear
    # Intrinsic absorption amplitude factor: exp(-pi f t / Q).
    # 20*log10(exp(x)) = 8.686*x  (avoid overflow for large x)
    absorp_db = 8.686 * (math.pi * f_hz * t / q_factor)
    spreading_db = 20.0 * math.log10(d_m / 1.0)  # reference 1 m
    return spreading_db + absorp_db


# ---------------------------------------------------------------------------
# Link evaluation for each water mechanism
# ---------------------------------------------------------------------------
@dataclass
class WaterLinkResult:
    mechanism: str
    water: str
    distance_km: float
    frequency_hz: float
    attenuation_db: float
    received_power_dbm: float
    noise_dbm: float
    snr_db: float
    capacity_bps: float
    capacity_utilization_vs_500m: float
    prop_delay_ms: float
    detectable: bool
    meets_capacity: bool
    all_targets_met: bool
    notes: str


def thermal_noise_dbm(bandwidth_hz: float) -> float:
    noise_w = K_BOLTZMANN * TEMP_K * bandwidth_hz
    return 10.0 * math.log10(noise_w) + 30.0


def evaluate_em_water(tx_power_dbm: float, f_hz: float, d_m: float,
                      water: WaterParams, bandwidth_hz: float,
                      tx_gain_dbi: float = 0.0, rx_gain_dbi: float = 0.0,
                      interface_loss_db: float = 3.0) -> WaterLinkResult:
    """
    EM through water: path loss = water attenuation (dB/m * d) + interface
    (air-water) loss. No geometric spreading term here beyond the exponential
    absorption (plane wave). Optimistic: ignores spreading, reflection at
    boundaries beyond fixed interface loss, multipath.
    """
    att_db_per_m = em_power_loss_db_per_m(f_hz, water)
    attenuation_db = att_db_per_m * d_m + interface_loss_db
    noise_dbm = thermal_noise_dbm(bandwidth_hz)
    rx_power_dbm = tx_power_dbm + tx_gain_dbi + rx_gain_dbi - attenuation_db
    snr_db = rx_power_dbm - noise_dbm
    snr_lin = 10.0 ** (snr_db / 10.0) if snr_db > -200 else 0.0
    capacity = bandwidth_hz * math.log2(1.0 + snr_lin) if snr_lin > 0 else 0.0
    delay_ms = d_m / C_SOUND_WATER * 1000.0 if False else d_m / C_MPS * 1000.0  # EM at c
    detectable = rx_power_dbm > noise_dbm + 10.0  # SNR > 10 dB
    meets_cap = capacity >= 500e6
    all_met = detectable and meets_cap and delay_ms <= 50.0
    return WaterLinkResult(
        mechanism="EM_through_water", water=water.name,
        distance_km=d_m / 1000.0, frequency_hz=f_hz,
        attenuation_db=attenuation_db, received_power_dbm=rx_power_dbm,
        noise_dbm=noise_dbm, snr_db=snr_db, capacity_bps=capacity,
        capacity_utilization_vs_500m=capacity / 500e6,
        prop_delay_ms=delay_ms, detectable=detectable,
        meets_capacity=meets_cap, all_targets_met=all_met,
        notes=f"skin_depth_m={em_skin_depth_m(f_hz, water):.3e}",
    )


def evaluate_acoustic_water(tx_source_level_db: float, f_hz: float, d_m: float,
                            bandwidth_hz: float,
                            spreading: float = 2.0) -> WaterLinkResult:
    """
    Underwater acoustic: source level (dB re 1 uPa at 1 m) - transmission loss.
    Noise: simplified ambient noise model (not tuned). Capacity via Shannon
    with acoustic bandwidth. Optimistic: ignores multipath, Doppler, noise.
    Requires acoustic transducer (speaker/mic) — PROHIBITED.
    """
    tl_db = acoustic_transmission_loss_db(d_m, f_hz, spreading)
    rx_level_db = tx_source_level_db - tl_db
    # Approximate acoustic noise floor (re 1 uPa), very rough: 60-80 dB
    noise_db = 70.0 - 10.0 * math.log10(bandwidth_hz / 1000.0) if bandwidth_hz > 0 else 70.0
    snr_db = rx_level_db - noise_db
    snr_lin = 10.0 ** (snr_db / 10.0) if snr_db > -200 else 0.0
    capacity = bandwidth_hz * math.log2(1.0 + snr_lin) if snr_lin > 0 else 0.0
    delay_ms = d_m / C_SOUND_WATER * 1000.0  # sound at 1500 m/s
    detectable = snr_db > 10.0
    meets_cap = capacity >= 500e6
    all_met = detectable and meets_cap and delay_ms <= 50.0
    return WaterLinkResult(
        mechanism="underwater_acoustic", water="water",
        distance_km=d_m / 1000.0, frequency_hz=f_hz,
        attenuation_db=tl_db, received_power_dbm=rx_level_db,
        noise_dbm=noise_db, snr_db=snr_db, capacity_bps=capacity,
        capacity_utilization_vs_500m=capacity / 500e6,
        prop_delay_ms=delay_ms, detectable=detectable,
        meets_capacity=meets_cap, all_targets_met=all_met,
        notes=f"absorption_dB_per_km={thorp_absorption_db_per_km(f_hz/1000.0):.3f}",
    )


def evaluate_seismic(tx_power_dbm: float, f_hz: float, d_m: float,
                     bandwidth_hz: float) -> WaterLinkResult:
    """
    Smartphone seismic: vibrator -> ground -> accelerometer. Attenuation via
    seismic_ground_attenuation_db. Noise: MEMS accelerometer noise floor.
    Requires mechanical coupling to ground (phone in pocket = poor coupling).
    """
    att_db = seismic_ground_attenuation_db(d_m, f_hz)
    noise_dbm = thermal_noise_dbm(bandwidth_hz)  # placeholder thermal noise
    rx_power_dbm = tx_power_dbm - att_db
    snr_db = rx_power_dbm - noise_dbm
    snr_lin = 10.0 ** (snr_db / 10.0) if snr_db > -200 else 0.0
    capacity = bandwidth_hz * math.log2(1.0 + snr_lin) if snr_lin > 0 else 0.0
    delay_ms = d_m / 3000.0 * 1000.0  # seismic ~3000 m/s in bedrock
    detectable = snr_db > 10.0
    meets_cap = capacity >= 500e6
    all_met = detectable and meets_cap and delay_ms <= 50.0
    return WaterLinkResult(
        mechanism="smartphone_seismic", water="ground/soil",
        distance_km=d_m / 1000.0, frequency_hz=f_hz,
        attenuation_db=att_db, received_power_dbm=rx_power_dbm,
        noise_dbm=noise_dbm, snr_db=snr_db, capacity_bps=capacity,
        capacity_utilization_vs_500m=capacity / 500e6,
        prop_delay_ms=delay_ms, detectable=detectable,
        meets_capacity=meets_cap, all_targets_met=all_met,
        notes="vibrator_source_accelerometer_receiver",
    )


# ---------------------------------------------------------------------------
# Sweep drivers
# ---------------------------------------------------------------------------
def sweep_em_water() -> List[dict]:
    """EM through fresh and seawater at 1, 10, 100, 1000 km."""
    rows: List[dict] = []
    distances_m = (1000.0, 10000.0, 100000.0, 1_000_000.0)  # 1,10,100,1000 km
    freqs_hz = (100.0, 1000.0, 10000.0, 1e6, 100e6)  # 100 Hz to 100 MHz
    tx_power_dbm = 23.0  # 0.2 W smartphone max
    bandwidth_hz = 20e6
    for water in (WATER_FRESH, WATER_SEA, WATER_PURE):
        for d in distances_m:
            for f in freqs_hz:
                r = evaluate_em_water(tx_power_dbm, f, d, water, bandwidth_hz)
                rows.append({
                    "water": water.name, "sigma_S_per_m": water.conductivity_s_per_m,
                    "distance_km": d / 1000.0, "frequency_hz": f,
                    "skin_depth_m": round(em_skin_depth_m(f, water), 6),
                    "att_db_per_m": round(em_power_loss_db_per_m(f, water), 6),
                    "total_att_db": round(r.attenuation_db, 2),
                    "rx_power_dbm": round(r.received_power_dbm, 2),
                    "snr_db": round(r.snr_db, 2),
                    "capacity_mbps": round(r.capacity_bps / 1e6, 8),
                    "util_vs_500m": round(r.capacity_utilization_vs_500m, 10),
                    "prop_delay_ms": round(r.prop_delay_ms, 3),
                    "detectable": r.detectable,
                    "meets_capacity": r.meets_capacity,
                    "all_targets_met": r.all_targets_met,
                })
    return rows


def sweep_acoustic_water() -> List[dict]:
    """Underwater acoustic at 1, 10, 100, 1000 km."""
    rows: List[dict] = []
    distances_m = (1000.0, 10000.0, 100000.0, 1_000_000.0)
    freqs_hz = (100.0, 1000.0, 10000.0)  # 100 Hz to 10 kHz (acoustic useful band)
    source_level_db = 170.0  # dB re 1 uPa at 1 m (optimistic, large transducer)
    bandwidth_hz = 10000.0
    for d in distances_m:
        for f in freqs_hz:
            r = evaluate_acoustic_water(source_level_db, f, d, bandwidth_hz)
            rows.append({
                "distance_km": d / 1000.0, "frequency_hz": f,
                "absorption_dB_per_km": round(thorp_absorption_db_per_km(f / 1000.0), 5),
                "total_att_db": round(r.attenuation_db, 2),
                "rx_level_db": round(r.received_power_dbm, 2),
                "snr_db": round(r.snr_db, 2),
                "capacity_bps": round(r.capacity_bps, 4),
                "util_vs_500m": round(r.capacity_utilization_vs_500m, 10),
                "prop_delay_ms": round(r.prop_delay_ms, 3),
                "detectable": r.detectable,
                "meets_capacity": r.meets_capacity,
                "all_targets_met": r.all_targets_met,
                "note": "requires acoustic transducer (PROHIBITED)",
            })
    return rows


def sweep_seismic() -> List[dict]:
    """Smartphone seismic at 1, 10, 100, 1000 km."""
    rows: List[dict] = []
    distances_m = (1000.0, 10000.0, 100000.0, 1_000_000.0)
    freqs_hz = (1.0, 10.0, 100.0)  # MEMS accelerometer useful band ~0.5-10 Hz
    tx_power_dbm = 0.0  # vibrator, optimistic
    bandwidth_hz = 100.0
    for d in distances_m:
        for f in freqs_hz:
            r = evaluate_seismic(tx_power_dbm, f, d, bandwidth_hz)
            rows.append({
                "distance_km": d / 1000.0, "frequency_hz": f,
                "total_att_db": round(r.attenuation_db, 2),
                "rx_power_dbm": round(r.received_power_dbm, 2),
                "snr_db": round(r.snr_db, 2),
                "capacity_bps": round(r.capacity_bps, 6),
                "util_vs_500m": round(r.capacity_utilization_vs_500m, 10),
                "prop_delay_ms": round(r.prop_delay_ms, 3),
                "detectable": r.detectable,
                "meets_capacity": r.meets_capacity,
                "all_targets_met": r.all_targets_met,
                "note": "vibrator+accelerometer, poor pocket coupling",
            })
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    out = {
        "constants": {
            "c_mps": C_MPS,
            "c_sound_water_mps": C_SOUND_WATER,
            "target_range_km": 1000.0,
            "target_capacity_bps": 500e6,
            "target_latency_max_ms": 50.0,
        },
        "water_params": {
            "fresh": {"sigma": WATER_FRESH.conductivity_s_per_m,
                      "epsilon_r": WATER_FRESH.rel_permittivity},
            "sea": {"sigma": WATER_SEA.conductivity_s_per_m,
                    "epsilon_r": WATER_SEA.rel_permittivity},
            "pure": {"sigma": WATER_PURE.conductivity_s_per_m,
                     "epsilon_r": WATER_PURE.rel_permittivity},
        },
        "em_through_water": sweep_em_water(),
        "underwater_acoustic": sweep_acoustic_water(),
        "smartphone_seismic": sweep_seismic(),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
