"""
hx241_500mbps_water.py
======================
Water-based communication deep-dive at the exact HX-241 targets:

  * Direct range per hop:       >= 1,000 km
  * Throughput:                 ~500 Mbps
  * One-way latency:            < 20 ms target, 50 ms max

Three sub-mechanisms (from HYP-08), deepened:

W1. EM propagation through water — water as propagation medium /
    modifier of electromagnetic fields. Complex propagation constant,
    skin depth delta = 1/alpha, power loss 8.686*2*alpha dB/m.
    CRITICAL constraint examined: two pocketed phones are NOT immersed
    in a continuous water column — only air, bodies, clothing between
    them. Water exists only within each body (~60% water). Also examined:
    body water as a dielectric load that detunes/degrades a phone-scale
    radiator (relative permittivity ~80 at low frequency), wavelength
    lambda vs antenna size (10 cm) — at frequencies where water is
    transparent (mHz), lambda is hundreds of km, so a 10 cm antenna is
    electrically infinitesimal (radiation resistance ~0, cannot radiate).

W2. Underwater acoustic — water as signal carrier (pressure wave).
    Thorp's absorption + geometric spreading. Requires acoustic
    transducers (speaker/microphone) which are PROHIBITED. Modeled for
    completeness: capacity and latency at 1,000 km.

W3. Smartphone seismic / mechanical — vibrator -> ground/earth ->
    accelerometer. Water-saturated ground as coupling medium. Poor
    pocket coupling (MyShake: phones bolted to shake tables record well;
    free/sliding phones clip amplitudes).

Water parameters (documented, not tuned):
- Fresh water: sigma = 0.01 S/m, epsilon_r = 80
- Sea water:   sigma = 5.0 S/m, epsilon_r = 80  (ITU-R P.527 world avg)
- Pure water:  sigma = 1e-6 S/m, epsilon_r = 80 (idealized lower bound,
               NOT realistic between pocketed phones)
- Body tissue: sigma ~0.28 S/m at 10–100 kHz, epsilon_r ~80 (Gabriel et al.)

NUMERICAL PREDICTION only — not hardware measurement. No result claimed
as achieved.

Citations:
- EM attenuation in water / skin depth: UT Austin EM lectures, ITU-R P.527,
  IMEKO TC4 2020, University of Glasgow RF-in-water
- Underwater acoustic attenuation: Thorp's formula, Francois-Garrison,
  ACM TOSN 3546827, Nature Reviews EE
- Body conductivity: Gabriel et al., niremf.ifac.cnr.it
- Smartphone seismic: MyShake (Science Advances 1501055), Sci. Rep. 2024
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
C_MPS = 299_792_458.0        # speed of light, m/s
C_SOUND_WATER = 1500.0       # speed of sound in water, m/s
MU0 = 4.0e-7 * math.pi       # vacuum permeability, H/m
EPS0 = 8.8541878128e-12      # vacuum permittivity, F/m
K_BOLTZMANN = 1.380649e-23   # Boltzmann constant, J/K
TEMP_K = 290.0               # noise temperature, K

TARGET_RANGE_KM = 1_000.0
TARGET_CAPACITY_BPS = 500e6
TARGET_LATENCY_MAX_MS = 50.0

PHONE_TX_POWER_DBM = 23.0    # 0.2 W smartphone cellular max
PHONE_ANTENNA_SIZE_M = 0.1   # 10 cm internal antenna


@dataclass
class WaterParams:
    name: str
    conductivity_s_per_m: float
    rel_permittivity: float
    description: str


WATER_FRESH = WaterParams(
    "fresh_water", 0.01, 80.0,
    "Fresh water, sigma ~0.01 S/m, epsilon_r ~80")
WATER_SEA = WaterParams(
    "sea_water", 5.0, 80.0,
    "Sea water, sigma ~5 S/m, epsilon_r ~80 (ITU-R P.527 world avg)")
WATER_PURE = WaterParams(
    "pure_water", 1e-6, 80.0,
    "Pure/deionized water, sigma ~1e-6 S/m (idealized lower bound)")
WATER_BODY = WaterParams(
    "body_tissue", 0.28, 80.0,
    "Human body tissue, sigma ~0.28 S/m at 10-100 kHz, epsilon_r ~80")


# ---------------------------------------------------------------------------
# EM attenuation in water (complex propagation constant)
# ---------------------------------------------------------------------------
def em_attenuation_np_per_m(f_hz: float, water: WaterParams) -> float:
    """alpha (Np/m) from gamma = alpha + j beta =
    j*omega*sqrt(mu*epsilon*(1 - j*sigma/(omega*epsilon)))."""
    omega = 2.0 * math.pi * f_hz
    mu = MU0  # mu_r ~ 1 for water/tissue
    epsilon = EPS0 * water.rel_permittivity
    sig = water.conductivity_s_per_m
    if omega * epsilon == 0:
        return float("inf")
    loss_tangent = sig / (omega * epsilon)
    alpha = omega * math.sqrt(mu * epsilon / 2.0) * (
        math.sqrt(1.0 + loss_tangent * loss_tangent) - 1.0) ** 0.5
    return alpha


def em_skin_depth_m(f_hz: float, water: WaterParams) -> float:
    """Skin depth delta = 1 / alpha (amplitude 1/e decay distance)."""
    alpha = em_attenuation_np_per_m(f_hz, water)
    return 1.0 / alpha if alpha > 0 else float("inf")


def em_power_loss_db_per_m(f_hz: float, water: WaterParams) -> float:
    """Power attenuation dB/m = 8.686 * 2 * alpha."""
    return 8.686 * 2.0 * em_attenuation_np_per_m(f_hz, water)


def em_wavelength_m(f_hz: float, water: WaterParams) -> float:
    """Wavelength in medium: lambda = 2 pi / beta, beta = Im(gamma)."""
    omega = 2.0 * math.pi * f_hz
    mu = MU0
    epsilon = EPS0 * water.rel_permittivity
    sig = water.conductivity_s_per_m
    if omega * epsilon == 0:
        return float("inf")
    loss_tangent = sig / (omega * epsilon)
    # beta = omega*sqrt(mu*epsilon/2) * (sqrt(1+tan^2) + 1)^0.5
    beta = omega * math.sqrt(mu * epsilon / 2.0) * (
        math.sqrt(1.0 + loss_tangent * loss_tangent) + 1.0) ** 0.5
    return 2.0 * math.pi / beta if beta > 0 else float("inf")


# ---------------------------------------------------------------------------
# Underwater acoustic (Thorp)
# ---------------------------------------------------------------------------
def thorp_absorption_db_per_km(f_khz: float) -> float:
    """Thorp's empirical absorption coefficient (dB/km), f in kHz."""
    f = f_khz
    return (0.11 * f * f / (1.0 + f * f)
            + 44.0 * f * f / (4100.0 + f * f)
            + 2.75e-4 * f * f + 0.003)


def acoustic_transmission_loss_db(d_m: float, f_hz: float,
                                  spreading: float = 2.0) -> float:
    """TL = k*10*log10(d_km) + d_km * a(f). Spherical spreading k=2."""
    d_km = d_m / 1000.0
    if d_km <= 0:
        return 0.0
    return (spreading * 10.0 * math.log10(max(d_km, 1e-9))
            + d_km * thorp_absorption_db_per_km(f_hz / 1000.0))


# ---------------------------------------------------------------------------
# Link evaluations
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
                      interface_loss_db: float = 6.0) -> WaterLinkResult:
    """EM through water: path loss = water attenuation + air-water
    interface loss. Plane wave (no spreading) — optimistic.
    interface_loss_db=6 dB accounts for air-water reflection at each
    boundary (optimistic: real air-water reflection is large at LF)."""
    att_db_per_m = em_power_loss_db_per_m(f_hz, water)
    attenuation_db = att_db_per_m * d_m + interface_loss_db
    noise_dbm = thermal_noise_dbm(bandwidth_hz)
    rx_power_dbm = tx_power_dbm - attenuation_db
    snr_db = rx_power_dbm - noise_dbm
    snr_lin = 10.0 ** (snr_db / 10.0) if snr_db > -200 else 0.0
    capacity = bandwidth_hz * math.log2(1.0 + snr_lin) if snr_lin > 0 else 0.0
    delay_ms = d_m / C_MPS * 1000.0  # EM at c
    detectable = rx_power_dbm > noise_dbm + 10.0
    meets_cap = capacity >= TARGET_CAPACITY_BPS
    all_met = detectable and meets_cap and delay_ms <= TARGET_LATENCY_MAX_MS
    lam = em_wavelength_m(f_hz, water)
    return WaterLinkResult(
        mechanism="EM_through_water", water=water.name,
        distance_km=d_m / 1000.0, frequency_hz=f_hz,
        attenuation_db=attenuation_db, received_power_dbm=rx_power_dbm,
        noise_dbm=noise_dbm, snr_db=snr_db, capacity_bps=capacity,
        capacity_utilization_vs_500m=capacity / TARGET_CAPACITY_BPS,
        prop_delay_ms=delay_ms, detectable=detectable,
        meets_capacity=meets_cap, all_targets_met=all_met,
        notes=(f"skin_depth_m={em_skin_depth_m(f_hz, water):.3e}, "
               f"wavelength_m={lam:.3e}, antenna/lambda="
               f"{PHONE_ANTENNA_SIZE_M/lam:.3e}") if lam != float("inf")
        else "skin_depth_inf")


def evaluate_acoustic_water(tx_source_level_db: float, f_hz: float,
                            d_m: float, bandwidth_hz: float,
                            spreading: float = 2.0) -> WaterLinkResult:
    """Underwater acoustic: source level - transmission loss. Shannon with
    acoustic bandwidth. Requires acoustic transducer — PROHIBITED."""
    tl_db = acoustic_transmission_loss_db(d_m, f_hz, spreading)
    rx_level_db = tx_source_level_db - tl_db
    noise_db = (70.0 - 10.0 * math.log10(bandwidth_hz / 1000.0)
                if bandwidth_hz > 0 else 70.0)
    snr_db = rx_level_db - noise_db
    snr_lin = 10.0 ** (snr_db / 10.0) if snr_db > -200 else 0.0
    capacity = bandwidth_hz * math.log2(1.0 + snr_lin) if snr_lin > 0 else 0.0
    delay_ms = d_m / C_SOUND_WATER * 1000.0  # sound at 1500 m/s
    detectable = snr_db > 10.0
    meets_cap = capacity >= TARGET_CAPACITY_BPS
    all_met = detectable and meets_cap and delay_ms <= TARGET_LATENCY_MAX_MS
    return WaterLinkResult(
        mechanism="underwater_acoustic", water="water",
        distance_km=d_m / 1000.0, frequency_hz=f_hz,
        attenuation_db=tl_db, received_power_dbm=rx_level_db,
        noise_dbm=noise_db, snr_db=snr_db, capacity_bps=capacity,
        capacity_utilization_vs_500m=capacity / TARGET_CAPACITY_BPS,
        prop_delay_ms=delay_ms, detectable=detectable,
        meets_capacity=meets_cap, all_targets_met=all_met,
        notes=(f"absorption_dB_per_km={thorp_absorption_db_per_km(f_hz/1000.0):.3f} "
               "(requires acoustic transducer - PROHIBITED)"))


def evaluate_seismic(tx_power_dbm: float, f_hz: float, d_m: float,
                     bandwidth_hz: float, q_factor: float = 50.0,
                     v_shear: float = 1000.0) -> WaterLinkResult:
    """Smartphone seismic: vibrator -> ground -> accelerometer.
    Attenuation: spherical spreading + intrinsic absorption exp(-pi f t/Q).
    Poor pocket coupling (not modeled as gain -> real-world worse)."""
    if d_m <= 0:
        att_db = 0.0
    else:
        t = d_m / v_shear
        absorp_db = 8.686 * (math.pi * f_hz * t / q_factor)
        spreading_db = 20.0 * math.log10(d_m / 1.0)
        att_db = spreading_db + absorp_db
    noise_dbm = thermal_noise_dbm(bandwidth_hz)
    rx_power_dbm = tx_power_dbm - att_db
    snr_db = rx_power_dbm - noise_dbm
    snr_lin = 10.0 ** (snr_db / 10.0) if snr_db > -200 else 0.0
    capacity = bandwidth_hz * math.log2(1.0 + snr_lin) if snr_lin > 0 else 0.0
    delay_ms = d_m / v_shear * 1000.0
    detectable = snr_db > 10.0
    meets_cap = capacity >= TARGET_CAPACITY_BPS
    all_met = detectable and meets_cap and delay_ms <= TARGET_LATENCY_MAX_MS
    return WaterLinkResult(
        mechanism="smartphone_seismic", water="water-saturated ground",
        distance_km=d_m / 1000.0, frequency_hz=f_hz,
        attenuation_db=att_db, received_power_dbm=rx_power_dbm,
        noise_dbm=noise_dbm, snr_db=snr_db, capacity_bps=capacity,
        capacity_utilization_vs_500m=capacity / TARGET_CAPACITY_BPS,
        prop_delay_ms=delay_ms, detectable=detectable,
        meets_capacity=meets_cap, all_targets_met=all_met,
        notes="vibrator_source_accelerometer_receiver; poor pocket coupling")


# ---------------------------------------------------------------------------
# Sweep drivers
# ---------------------------------------------------------------------------
def sweep_em_water() -> List[dict]:
    rows: List[dict] = []
    distances_m = (1e3, 1e4, 1e5, 1e6)  # 1, 10, 100, 1000 km
    freqs_hz = (100.0, 1000.0, 1e4, 1e5, 1e6, 1e8)  # 100 Hz to 100 MHz
    tx_power_dbm = PHONE_TX_POWER_DBM
    bandwidth_hz = 20e6
    for water in (WATER_PURE, WATER_FRESH, WATER_SEA, WATER_BODY):
        for d in distances_m:
            for f in freqs_hz:
                r = evaluate_em_water(tx_power_dbm, f, d, water, bandwidth_hz)
                rows.append({
                    "water": water.name,
                    "sigma_S_per_m": water.conductivity_s_per_m,
                    "distance_km": d / 1000.0,
                    "frequency_hz": f,
                    "skin_depth_m": round(em_skin_depth_m(f, water), 6),
                    "wavelength_m": round(em_wavelength_m(f, water), 6),
                    "antenna_over_lambda": round(
                        PHONE_ANTENNA_SIZE_M / em_wavelength_m(f, water), 6)
                    if em_wavelength_m(f, water) != float("inf") else None,
                    "att_db_per_m": round(em_power_loss_db_per_m(f, water), 6),
                    "total_att_db": round(r.attenuation_db, 2),
                    "rx_power_dbm": round(r.received_power_dbm, 2),
                    "snr_db": round(r.snr_db, 2),
                    "capacity_mbps": round(r.capacity_bps / 1e6, 8),
                    "util_vs_500m": round(
                        r.capacity_utilization_vs_500m, 10),
                    "prop_delay_ms": round(r.prop_delay_ms, 3),
                    "detectable": r.detectable,
                    "meets_capacity": r.meets_capacity,
                    "all_targets_met": r.all_targets_met,
                    "notes": r.notes,
                })
    return rows


def sweep_acoustic_water() -> List[dict]:
    rows: List[dict] = []
    distances_m = (1e3, 1e4, 1e5, 1e6)
    freqs_hz = (100.0, 1000.0, 1e4)  # 100 Hz to 10 kHz
    source_level_db = 170.0  # optimistic large transducer
    bandwidth_hz = 10000.0
    for d in distances_m:
        for f in freqs_hz:
            r = evaluate_acoustic_water(source_level_db, f, d, bandwidth_hz)
            rows.append({
                "distance_km": d / 1000.0,
                "frequency_hz": f,
                "absorption_dB_per_km": round(
                    thorp_absorption_db_per_km(f / 1000.0), 5),
                "total_att_db": round(r.attenuation_db, 2),
                "rx_level_db": round(r.received_power_dbm, 2),
                "snr_db": round(r.snr_db, 2),
                "capacity_bps": round(r.capacity_bps, 4),
                "util_vs_500m": round(r.capacity_utilization_vs_500m, 10),
                "prop_delay_ms": round(r.prop_delay_ms, 3),
                "detectable": r.detectable,
                "meets_capacity": r.meets_capacity,
                "all_targets_met": r.all_targets_met,
                "note": "requires acoustic transducer (speaker/mic) - PROHIBITED",
            })
    return rows


def sweep_seismic() -> List[dict]:
    rows: List[dict] = []
    distances_m = (1e3, 1e4, 1e5, 1e6)
    freqs_hz = (1.0, 10.0, 100.0)
    tx_power_dbm = 0.0  # vibrator, optimistic
    bandwidth_hz = 100.0
    for d in distances_m:
        for f in freqs_hz:
            r = evaluate_seismic(tx_power_dbm, f, d, bandwidth_hz)
            rows.append({
                "distance_km": d / 1000.0,
                "frequency_hz": f,
                "total_att_db": round(r.attenuation_db, 2),
                "rx_power_dbm": round(r.received_power_dbm, 2),
                "snr_db": round(r.snr_db, 2),
                "capacity_bps": round(r.capacity_bps, 6),
                "util_vs_500m": round(r.capacity_utilization_vs_500m, 10),
                "prop_delay_ms": round(r.prop_delay_ms, 3),
                "detectable": r.detectable,
                "meets_capacity": r.meets_capacity,
                "all_targets_met": r.all_targets_met,
                "note": "vibrator+accelerometer; poor pocket coupling",
            })
    return rows


def body_water_dielectric_loading() -> dict:
    """
    Body water (~60%, epsilon_r ~80) as dielectric load on a phone-scale
    radiator. A phone pressed against the body sees a high-epsilon load
    that detunes any internal antenna/coil and increases loss. Computed:
    wavelength in body tissue at candidate frequencies vs antenna size.
    """
    rows: List[dict] = []
    for f_hz in (100e3, 1e6, 10e6, 100e6, 1e9):
        lam = em_wavelength_m(f_hz, WATER_BODY)
        rows.append({
            "frequency_hz": f_hz,
            "wavelength_in_body_m": round(lam, 6) if lam != float("inf") else None,
            "antenna_over_lambda": round(
                PHONE_ANTENNA_SIZE_M / lam, 6) if lam != float("inf") else None,
            "skin_depth_m": round(em_skin_depth_m(f_hz, WATER_BODY), 6),
            "att_db_per_m": round(em_power_loss_db_per_m(f_hz, WATER_BODY), 6),
            "electrically_small_antenna": (
                PHONE_ANTENNA_SIZE_M / lam < 0.01) if lam != float("inf") else True,
        })
    return {
        "mechanism": "body water as dielectric load on phone radiator",
        "note": "Body tissue (epsilon_r~80, sigma~0.28 S/m) loads any "
                "internal conductor; at frequencies where the body is "
                "somewhat transparent the wavelength is far larger than "
                "the 10 cm antenna (electrically infinitesimal, cannot "
                "radiate); at higher frequencies attenuation is severe.",
        "frequency_sweep": rows,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    out = {
        "constants": {
            "c_mps": C_MPS,
            "c_sound_water_mps": C_SOUND_WATER,
            "k_boltzmann": K_BOLTZMANN,
            "temp_k": TEMP_K,
            "phone_tx_power_dbm": PHONE_TX_POWER_DBM,
            "phone_antenna_size_m": PHONE_ANTENNA_SIZE_M,
        },
        "targets": {
            "range_km": TARGET_RANGE_KM,
            "capacity_bps": TARGET_CAPACITY_BPS,
            "latency_max_ms": TARGET_LATENCY_MAX_MS,
        },
        "water_params": {
            "fresh": {"sigma": WATER_FRESH.conductivity_s_per_m,
                      "epsilon_r": WATER_FRESH.rel_permittivity},
            "sea": {"sigma": WATER_SEA.conductivity_s_per_m,
                    "epsilon_r": WATER_SEA.rel_permittivity},
            "pure": {"sigma": WATER_PURE.conductivity_s_per_m,
                     "epsilon_r": WATER_PURE.rel_permittivity},
            "body": {"sigma": WATER_BODY.conductivity_s_per_m,
                     "epsilon_r": WATER_BODY.rel_permittivity},
        },
        "critical_constraint": (
            "No continuous water column exists between two pocketed phones "
            "(only air, bodies, clothing). Water-only results are therefore "
            "physically irrelevant to the pocketed-phone scenario; body "
            "tissue is modeled only as dielectric load (see "
            "body_water_dielectric_loading)."),
        "em_through_water": sweep_em_water(),
        "underwater_acoustic": sweep_acoustic_water(),
        "smartphone_seismic": sweep_seismic(),
        "body_water_dielectric_loading": body_water_dielectric_loading(),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
