"""
water_hop_model.py
==================
Computational model for water-based communication over a 50-100 km hop
between two bare servers (CPU + transistors only, no radio/speaker/mic/
camera/screen). Water is the propagation medium.

Two physical mechanisms are modeled:
  W1. Galvanic/conduction coupling through water — two electrodes in
      contact with water, AC current injected at Tx flows through the
      water and is sensed as voltage at Rx. Resistance dominated by
      electrode spreading, not distance (for monopole), but dipole-dipole
      voltage falls as 1/L^3.
  W2. EM wave propagation through water — skin-depth attenuation.
      At 50-100 km only ELF (sub-Hz to few Hz) penetrates; antenna is
      electrically tiny -> radiation resistance ~0.

All parameters documented; nothing hardcoded to force success.
Output is a NUMERICAL PREDICTION — not hardware measurement.

Physics (cited):
- Electrode spreading resistance, electrode-electrolyte double layer
  (Bard & Faulkner, Electrochemical Methods; standard electrochemistry)
- Point source in conducting medium: E = rho*I/(2*pi*r^2) (hemispherical)
- EM skin depth in conductor: delta = sqrt(2/(sigma*omega*mu))
  (UT Austin EM lectures; ITU-R P.527; geophysics skin-depth tables)
- US Navy ELF: 76 Hz penetrates seawater to hundreds of feet but needs
  28-45 km antenna arrays and runs at 0.016-0.03 bps [navy-radio.org;
  FAS ELF page]
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from typing import List, Tuple, Dict


# ---------------------------------------------------------------------------
# Legitimate physical constants (not tuned)
# ---------------------------------------------------------------------------
MU0 = 4.0e-7 * math.pi        # vacuum permeability, H/m
EPS0 = 8.8541878128e-12       # vacuum permittivity, F/m
K_BOLTZMANN = 1.380649e-23    # Boltzmann constant, J/K
TEMP_K = 290.0                # noise temperature, K
ELECTRON_CHARGE = 1.602176634e-19  # C


# ---------------------------------------------------------------------------
# Water conductivity / permittivity (documented, not tuned)
# ---------------------------------------------------------------------------
@dataclass
class Water:
    name: str
    sigma_s_per_m: float      # electrical conductivity
    epsilon_r: float          # relative permittivity (low-freq)
    description: str


WATER_FRESH = Water(
    "fresh_water", 0.01, 80.0,
    "Fresh water, sigma ~0.01 S/m (ITU-R P.527; scirp EM into fresh water)",
)
WATER_SEA = Water(
    "sea_water", 5.0, 80.0,
    "Sea water, sigma ~5 S/m world average (ITU-R P.527)",
)
WATER_PURE = Water(
    "pure_water", 1e-6, 80.0,
    "Pure/deionized water, sigma ~1e-6 S/m (idealized lower bound)",
)


# ---------------------------------------------------------------------------
# Electrode-electrolyte interface model
# ---------------------------------------------------------------------------
@dataclass
class Electrode:
    area_m2: float            # geometric area in contact with water
    radius_m: float           # effective radius (for spreading resistance)
    c_dl_f_per_m2: float      # double-layer capacitance per area, F/m^2
    r_ct_ohm_m2: float        # charge-transfer resistance per area, ohm*m^2


def electrode_default(area_m2: float = 1e-4, radius_m: float = 5.7e-3) -> Electrode:
    """Default electrode: 1 cm^2 area, ~5.7 mm radius disc, typical interface."""
    return Electrode(
        area_m2=area_m2,
        radius_m=radius_m,
        c_dl_f_per_m2=50e-6,     # 50 uF/cm^2 typical double-layer
        r_ct_ohm_m2=1000.0,      # 1000 ohm*cm^2 typical charge transfer
    )


def electrode_impedance(el: Electrode, f_hz: float, water: Water) -> complex:
    """
    Electrode-electrolyte interface impedance.
    Parallel of double-layer capacitance C_dl = c_dl_per_area * area
    and charge-transfer resistance R_ct = r_ct_per_area / area.
    Z = (R_ct || 1/(j*w*C_dl))  +  Warburg (ignored, low-freq approx)
    """
    w = 2.0 * math.pi * f_hz
    c_dl = el.c_dl_f_per_m2 * el.area_m2
    r_ct = el.r_ct_ohm_m2 / el.area_m2
    z_c = 1.0 / (1j * w * c_dl) if (w * c_dl) > 0 else complex(float("inf"), 0)
    z_el = (r_ct * z_c) / (r_ct + z_c) if abs(r_ct + z_c) > 0 else complex(0, 0)
    return z_el


def spreading_resistance_ohm(rho_ohm_m: float, radius_m: float) -> float:
    """
    Spreading resistance of a disc electrode of radius r on a semi-infinite
    conducting medium: R = rho / (4 * r)  (circular electrode, confluent
    with surface) — approx. Some texts use rho/(2*pi*r) for a hemisphere;
    we use rho/(4*r) for a disc electrode flush with surface.
    """
    return rho_ohm_m / (4.0 * radius_m) if radius_m > 0 else float("inf")


# ---------------------------------------------------------------------------
# W1: Galvanic/conduction coupling through water
# ---------------------------------------------------------------------------
@dataclass
class GalvanicLink:
    water: Water
    el_tx: Electrode
    el_rx: Electrode
    distance_m: float       # separation between Tx and Rx electrode pairs
    tx_voltage_v: float     # applied AC voltage amplitude (peak)
    f_hz: float             # drive frequency
    config: str             # "monopole" or "dipole_dipole"


def galvanic_received_voltage(link: GalvanicLink) -> Dict[str, float]:
    """
    Received differential voltage at Rx for a galvanic link through water.

    Configurations:
      - "monopole": Tx injects current from one electrode into water, return
                    at distant ground. Rx measures voltage between its
                    electrode and distant ground. Field falls as 1/L (best case).
                    Requires Earth/ground return at both ends.
      - "monopole_dipole": Tx monopole, Rx dipole (two electrodes measuring
                    local field gradient). Falls as 1/L^2.
      - "dipole_dipole": Tx drives current between two electrodes spaced d_tx;
                    Rx measures between two electrodes spaced d_rx. Falls as
                    ~1/L^3 for L >> electrode spacing.

    Includes electrode-electrolyte interface impedance in series.
    """
    rho = 1.0 / link.water.sigma_s_per_m if link.water.sigma_s_per_m > 0 else float("inf")
    w = 2.0 * math.pi * link.f_hz

    # Interface impedances
    z_tx = electrode_impedance(link.el_tx, link.f_hz, link.water)
    z_rx = electrode_impedance(link.el_rx, link.f_hz, link.water)

    # Spreading resistances (electrode -> bulk water)
    r_spread_tx = spreading_resistance_ohm(rho, link.el_tx.radius_m)
    r_spread_rx = spreading_resistance_ohm(rho, link.el_rx.radius_m)

    # Water-path resistance between electrodes.
    if link.config == "monopole":
        # Monopole-monopole: path dominated by electrode spreading resistance,
        # distance enters only through the 1/L potential field (handled below).
        r_water = r_spread_tx + r_spread_rx
    elif link.config == "monopole_dipole":
        # Tx monopole -> Rx dipole: Rx electrode pair samples field gradient
        area_eff = math.pi * max(link.el_tx.radius_m, link.el_rx.radius_m) ** 2
        r_water = rho * link.distance_m / area_eff if area_eff > 0 else float("inf")
    else:
        # dipole-dipole
        area_eff = math.pi * max(link.el_tx.radius_m, link.el_rx.radius_m) ** 2
        r_water = rho * link.distance_m / area_eff if area_eff > 0 else float("inf")

    # Total series impedance seen by source
    z_total = z_tx + complex(r_spread_tx + r_water + r_spread_rx, 0) + z_rx

    # Current driven by source
    i_tx_a = abs(link.tx_voltage_v / z_total) if abs(z_total) > 0 else 0.0

    # Received voltage
    L = max(link.distance_m, 1.0)
    d_rx = 2.0 * link.el_rx.radius_m  # Rx electrode pair separation ~ diameter
    d_tx = 2.0 * link.el_tx.radius_m

    if link.config == "monopole":
        # Monopole source, monopole receiver (vs distant ground):
        # V(L) = rho * I / (2 * pi * L)   (hemispherical spreading)
        v_rx = abs(rho * i_tx_a / (2.0 * math.pi * L))
    elif link.config == "monopole_dipole":
        # Tx monopole, Rx dipole: field E = rho*I/(2*pi*L^2), projected on d_rx
        e_field = rho * i_tx_a / (2.0 * math.pi * L ** 2)
        v_rx = abs(e_field * d_rx)
    else:
        # Dipole-dipole: falls as ~1/L^3 for collinear dipoles
        v_rx = abs(rho * i_tx_a * d_tx * d_rx / (2.0 * math.pi * L ** 3))

    # Noise: thermal noise in total resistance + electrode noise
    r_total_real = abs(z_total.real)
    noise_v = math.sqrt(4.0 * K_BOLTZMANN * TEMP_K * r_total_real * 1.0)  # per sqrt Hz, 1 Hz BW
    # Electrode flicker/excess noise — conservative: 10x thermal at low f
    noise_v *= (1.0 + 10.0 / max(link.f_hz, 0.1))

    snr = v_rx / noise_v if noise_v > 0 else float("inf")
    snr_db = 20.0 * math.log10(snr) if snr > 0 else float("-inf")

    return {
        "rho_ohm_m": rho,
        "z_tx_ohm": abs(z_tx),
        "z_rx_ohm": abs(z_rx),
        "r_spread_tx_ohm": r_spread_tx,
        "r_spread_rx_ohm": r_spread_rx,
        "r_water_ohm": r_water,
        "z_total_ohm": abs(z_total),
        "i_tx_a": i_tx_a,
        "v_rx_v": v_rx,
        "noise_v_per_sqrthz": noise_v,
        "snr_db": snr_db,
        "detectable_snr5": snr_db >= 5.0,
        "detectable_snr0": snr_db >= 0.0,
    }


def galvanic_sweep_distance() -> List[dict]:
    """Received voltage & SNR vs distance for fresh & sea water."""
    rows: List[dict] = []
    for water_name, water in (("fresh", WATER_FRESH), ("sea", WATER_SEA),
                              ("pure", WATER_PURE)):
        for config in ("monopole", "monopole_dipole", "dipole_dipole"):
            el = electrode_default(area_m2=1e-4, radius_m=5.7e-3)  # 1 cm^2
            for d_km in (1.0, 5.0, 10.0, 50.0, 100.0, 200.0):
                link = GalvanicLink(water, el, el, d_km * 1000.0,
                                    tx_voltage_v=5.0, f_hz=10.0,
                                    config=config)
                r = galvanic_received_voltage(link)
                rows.append({
                    "water": water_name, "sigma": water.sigma_s_per_m,
                    "config": config, "distance_km": d_km,
                    "f_hz": link.f_hz, "tx_voltage_v": link.tx_voltage_v,
                    "electrode_area_cm2": link.el_tx.area_m2 * 1e4,
                    "z_total_ohm": round(r["z_total_ohm"], 3),
                    "i_tx_ma": round(r["i_tx_a"] * 1000, 4),
                    "v_rx_uv": round(r["v_rx_v"] * 1e6, 4),
                    "noise_uv": round(r["noise_v_per_sqrthz"] * 1e6, 4),
                    "snr_db": round(r["snr_db"], 2),
                    "detectable_snr5": r["detectable_snr5"],
                    "detectable_snr0": r["detectable_snr0"],
                })
    return rows


def galvanic_sweep_electrode() -> List[dict]:
    """Effect of electrode area on 50 km link."""
    rows: List[dict] = []
    water = WATER_FRESH
    config = "monopole"
    for area_cm2 in (0.1, 1.0, 10.0, 100.0, 1000.0):
        area_m2 = area_cm2 * 1e-4
        radius_m = math.sqrt(area_m2 / math.pi)
        el = electrode_default(area_m2=area_m2, radius_m=radius_m)
        for d_km in (50.0, 100.0):
            link = GalvanicLink(water, el, el, d_km * 1000.0,
                                tx_voltage_v=5.0, f_hz=10.0, config=config)
            r = galvanic_received_voltage(link)
            rows.append({
                "electrode_area_cm2": area_cm2, "radius_mm": radius_m * 1000,
                "distance_km": d_km, "f_hz": 10.0, "tx_voltage_v": 5.0,
                "z_total_ohm": round(r["z_total_ohm"], 3),
                "i_tx_ma": round(r["i_tx_a"] * 1000, 4),
                "v_rx_uv": round(r["v_rx_v"] * 1e6, 4),
                "snr_db": round(r["snr_db"], 2),
                "detectable_snr5": r["detectable_snr5"],
            })
    return rows


def galvanic_best_case() -> List[dict]:
    """Best-case monopole: large m^2 electrodes, fresh water, 50 & 100 km.
    This is the upper bound of what water conduction can do with
    generous (but still passive, server-scale) electrodes."""
    rows: List[dict] = []
    water = WATER_FRESH
    config = "monopole"
    for area_m2 in (1e-4, 1e-2, 0.1, 1.0, 10.0):  # 1 cm^2 to 10 m^2
        radius_m = math.sqrt(area_m2 / math.pi)
        el = electrode_default(area_m2=area_m2, radius_m=radius_m)
        for d_km in (50.0, 100.0):
            for tx_v in (5.0, 100.0, 1000.0):
                link = GalvanicLink(water, el, el, d_km * 1000.0,
                                    tx_voltage_v=tx_v, f_hz=10.0,
                                    config=config)
                r = galvanic_received_voltage(link)
                rows.append({
                    "electrode_area_m2": area_m2, "radius_m": round(radius_m, 3),
                    "distance_km": d_km, "f_hz": 10.0, "tx_voltage_v": tx_v,
                    "z_total_ohm": round(r["z_total_ohm"], 3),
                    "i_tx_a": round(r["i_tx_a"], 4),
                    "v_rx_uv": round(r["v_rx_v"] * 1e6, 4),
                    "snr_db": round(r["snr_db"], 2),
                    "detectable_snr5": r["detectable_snr5"],
                })
    return rows


# ---------------------------------------------------------------------------
# W2: EM wave propagation through water (skin depth)
# ---------------------------------------------------------------------------
def em_skin_depth_m(f_hz: float, water: Water) -> float:
    """Skin depth delta = sqrt(2/(sigma*omega*mu)) for good conductor."""
    omega = 2.0 * math.pi * f_hz
    sigma = water.sigma_s_per_m
    if sigma <= 0:
        return float("inf")
    return math.sqrt(2.0 / (sigma * omega * MU0))


def em_attenuation_db_per_km(f_hz: float, water: Water) -> float:
    """Power attenuation in dB/km = 8.686 * 2000 * alpha where alpha=1/delta."""
    delta = em_skin_depth_m(f_hz, water)
    if delta == float("inf") or delta <= 0:
        return 0.0
    # amplitude attenuation per meter = 1/delta (Np/m); power = 2/delta
    # dB/km = 8.686 * (2/delta) * 1000
    return 8.686 * 2.0 * 1000.0 / delta


def em_link_100km() -> List[dict]:
    """EM through water at 50 & 100 km across ELF frequencies."""
    rows: List[dict] = []
    for water_name, water in (("fresh", WATER_FRESH), ("sea", WATER_SEA),
                              ("pure", WATER_PURE)):
        for f_hz in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0):
            for d_km in (50.0, 100.0):
                delta = em_skin_depth_m(f_hz, water)
                att_db_km = em_attenuation_db_per_km(f_hz, water)
                total_att_db = att_db_km * d_km
                # wavelength in water (for good conductor, lambda ~ 2*pi*delta)
                lambda_m = 2.0 * math.pi * delta if delta != float("inf") else float("inf")
                rows.append({
                    "water": water_name, "sigma": water.sigma_s_per_m,
                    "f_hz": f_hz, "distance_km": d_km,
                    "skin_depth_m": round(delta, 4) if delta != float("inf") else "inf",
                    "skin_depth_km": round(delta / 1000.0, 4) if delta != float("inf") else "inf",
                    "wavelength_m": round(lambda_m, 2) if lambda_m != float("inf") else "inf",
                    "att_db_per_km": round(att_db_km, 4),
                    "total_att_db": round(total_att_db, 2),
                    "survives_50db": total_att_db < 50.0,
                })
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    out = {
        "constants": {
            "MU0_H_per_m": MU0,
            "K_BOLTZMANN": K_BOLTZMANN,
            "TEMP_K": TEMP_K,
            "detection_snr_db": 5.0,
        },
        "water_params": {
            w.name: {"sigma_S_per_m": w.sigma_s_per_m,
                     "epsilon_r": w.epsilon_r,
                     "description": w.description}
            for w in (WATER_FRESH, WATER_SEA, WATER_PURE)
        },
        "galvanic_distance_sweep": galvanic_sweep_distance(),
        "galvanic_electrode_sweep": galvanic_sweep_electrode(),
        "galvanic_best_case": galvanic_best_case(),
        "em_100km": em_link_100km(),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
