"""
unexplored_mechanisms.py
========================
Investigation of additional communication mechanisms using ONLY internal
smartphone hardware, not yet covered by HYP-01 through HYP-12:

  U1. Piezoelectric body-borne vibration — LRA as vibration source,
      accelerometer/LRA as receiver through body structure (bone conduction).
      Body is an excellent mechanical conductor; structural vibration can
      travel meters through the body.

  U2. Electrostatic induction — static charge on phone body/chassis.
      Moving/charging the phone chassis creates time-varying electric field.
      Receiver senses via capacitive touch-controller electrode.

  U3. IR proximity sensor — internal IR LED (proximity sensor) + IR
      photodiode (proximity sensor receiver). Built into many phones.
      Range limited by pocket fabric (IR blocked by fabric).

  U4. UWB internal chip — Ultra-Wideband (3.1-10.6 GHz) internal in modern
      phones (Apple U1, etc.). Used for ranging/data. Short range but
      high bandwidth. Examined as internal hardware transducer.

All parameters documented; nothing hardcoded to force success.
Output is a NUMERICAL PREDICTION — not hardware measurement.

Citations:
- Piezoelectric effect / body-borne vibration: standard biomechanics
- Electrostatic induction: standard electrostatics
- IR proximity sensor: standard proximity sensor operation (IR LED + photodiode)
- UWB: IEEE 802.15.4z, Apple U1, Qualcomm, etc.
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
MU0 = 4.0e-7 * math.pi        # vacuum permeability, H/m
EPS0 = 8.8541878128e-12       # vacuum permittivity, F/m
K_BOLTZMANN = 1.380649e-23    # Boltzmann constant, J/K
TEMP_K = 290.0                 # noise temperature, K
C_MPS = 299_792_458.0         # speed of light, m/s


# ---------------------------------------------------------------------------
# U1: Piezoelectric body-borne vibration
# ---------------------------------------------------------------------------
@dataclass
class BodyVibrationLink:
    tx_force_n: float         # LRA force amplitude, N
    f_hz: float               # vibration frequency, Hz
    distance_m: float         # separation along body, m
    body_density_kg_m3: float # body tissue density, kg/m^3
    body_youngs_modulus_pa: float # Young's modulus, Pa
    body_damping: float       # damping coefficient, Np/m
    accelerometer_noise_g: float # accelerometer noise, g (g=9.81 m/s^2)


def body_wave_speed(density: float, youngs: float) -> float:
    """Longitudinal wave speed in body tissue: v = sqrt(E/rho)."""
    return math.sqrt(youngs / density) if density > 0 else 0.0


def body_attenuation_np_per_m(f_hz: float, damping: float,
                              density: float, youngs: float) -> float:
    """Attenuation coefficient for longitudinal wave in viscoelastic tissue."""
    v = body_wave_speed(density, youngs)
    omega = 2.0 * math.pi * f_hz
    # Simplified viscoelastic attenuation: alpha ~ damping * omega^2 / (2 * rho * v^3)
    alpha = damping * omega * omega / (2.0 * density * v * v * v) if v > 0 else float("inf")
    return alpha


def vibration_received_acceleration(link: BodyVibrationLink) -> Dict[str, float]:
    """
    Received acceleration at accelerometer from body-borne vibration.
    Point force source in infinite elastic medium:
        displacement u ~ F / (4*pi*rho*v^2*r) * exp(-alpha*r)
        acceleration a = -omega^2 * u
    """
    v = body_wave_speed(link.body_density_kg_m3, link.body_youngs_modulus_pa)
    omega = 2.0 * math.pi * link.f_hz
    r = max(link.distance_m, 0.01)  # min 1 cm
    alpha = body_attenuation_np_per_m(link.f_hz, link.body_damping,
                                      link.body_density_kg_m3,
                                      link.body_youngs_modulus_pa)

    # Displacement amplitude from point force
    denom = 4.0 * math.pi * link.body_density_kg_m3 * v * v * r
    if denom == 0:
        u = 0.0
    else:
        u = link.tx_force_n / denom * math.exp(-alpha * r)

    # Acceleration amplitude
    a_m_s2 = omega * omega * abs(u)

    # Convert to g
    a_g = a_m_s2 / 9.81

    # Noise: accelerometer noise floor
    noise_g = link.accelerometer_noise_g

    snr = a_g / noise_g if noise_g > 0 else float("inf")
    snr_db = 20.0 * math.log10(snr) if snr > 0 else float("-inf")

    return {
        "wave_speed_m_s": v,
        "alpha_np_per_m": alpha,
        "displacement_m": u,
        "acceleration_m_s2": a_m_s2,
        "acceleration_g": a_g,
        "noise_g": noise_g,
        "snr_db": snr_db,
        "detectable_snr5": snr_db >= 5.0,
        "detectable_snr0": snr_db >= 0.0,
    }


def vibration_sweep() -> List[dict]:
    """Body-borne vibration: SNR vs distance for various frequencies."""
    rows: List[dict] = []
    # Body tissue properties (documented)
    density = 1050.0      # kg/m^3, soft tissue
    youngs = 10000.0      # Pa, soft tissue Young's modulus (~10 kPa)
    damping = 1.0         # Np/m, damping coefficient (estimated)
    accelerometer_noise_g = 1e-4  # 0.1 mg/g typical MEMS accelerometer noise
    tx_force_n = 0.1      # 0.1 N LRA force amplitude (estimated)

    for f_hz in (10.0, 50.0, 100.0, 200.0):
        for d_m in (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0):
            link = BodyVibrationLink(
                tx_force_n=tx_force_n, f_hz=f_hz, distance_m=d_m,
                body_density_kg_m3=density,
                body_youngs_modulus_pa=youngs,
                body_damping=damping,
                accelerometer_noise_g=accelerometer_noise_g,
            )
            r = vibration_received_acceleration(link)
            rows.append({
                "f_hz": f_hz, "distance_m": d_m, "distance_cm": d_m * 100,
                "wave_speed_m_s": round(r["wave_speed_m_s"], 1),
                "alpha_np_per_m": round(r["alpha_np_per_m"], 6),
                "acceleration_g": round(r["acceleration_g"], 8),
                "noise_g": r["noise_g"],
                "snr_db": round(r["snr_db"], 2),
                "detectable_snr5": r["detectable_snr5"],
                "detectable_snr0": r["detectable_snr0"],
            })
    return rows


# ---------------------------------------------------------------------------
# U2: Electrostatic induction (static charge on chassis)
# ---------------------------------------------------------------------------
@dataclass
class ElectrostaticLink:
    charge_c: float           # charge on phone chassis, C
    distance_m: float         # separation, m
    receiver_area_m2: float   # receiver electrode area, m^2
    receiver_distance_m: float # receiver electrode distance from phone, m
    electrometer_noise_v: float # electrometer voltage noise, V


def electrostatic_received_voltage(link: ElectrostaticLink) -> Dict[str, float]:
    """
    Phone chassis as charged sphere (radius r). Potential at distance r:
        V = Q / (4*pi*eps0*r)
    Receiver measures potential difference between two points or
    capacitively couples to phone's field.
    """
    r = max(link.distance_m, 0.01)
    # Potential from point charge (chassis approximated as point)
    v_phone = link.charge_c / (4.0 * math.pi * EPS0 * r)

    # Receiver capacitively couples: fraction of phone's potential
    # Coupling factor ~ area_receiver / (4*pi*r^2) for small receiver
    area_factor = link.receiver_area_m2 / (4.0 * math.pi * r * r)
    area_factor = min(area_factor, 1.0)

    v_rx = abs(v_phone * area_factor)

    # Noise
    noise_v = link.electrometer_noise_v

    snr = v_rx / noise_v if noise_v > 0 else float("inf")
    snr_db = 20.0 * math.log10(snr) if snr > 0 else float("-inf")

    return {
        "v_phone_v": v_phone,
        "area_factor": area_factor,
        "v_rx_v": v_rx,
        "noise_v": noise_v,
        "snr_db": snr_db,
        "detectable_snr5": snr_db >= 5.0,
        "detectable_snr0": snr_db >= 0.0,
    }


def electrostatic_sweep() -> List[dict]:
    """Electrostatic: SNR vs distance and charge."""
    rows: List[dict] = []
    # Charge on phone body: typical static charge 1e-9 to 1e-6 C
    receiver_area_m2 = 1e-4  # 1 cm^2 touch electrode
    electrometer_noise_v = 1e-6  # 1 uV electrometer noise (optimistic)

    for charge_c in (1e-9, 1e-8, 1e-7, 1e-6):
        for d_m in (0.01, 0.05, 0.1, 0.2, 0.5, 1.0):
            link = ElectrostaticLink(
                charge_c=charge_c, distance_m=d_m,
                receiver_area_m2=receiver_area_m2,
                receiver_distance_m=0.01,
                electrometer_noise_v=electrometer_noise_v,
            )
            r = electrostatic_received_voltage(link)
            rows.append({
                "charge_c": charge_c, "charge_nC": charge_c * 1e9,
                "distance_m": d_m, "distance_cm": d_m * 100,
                "v_phone_v": round(r["v_phone_v"], 6),
                "area_factor": round(r["area_factor"], 8),
                "v_rx_uv": round(r["v_rx_v"] * 1e6, 4),
                "noise_uv": round(r["noise_v"] * 1e6, 4),
                "snr_db": round(r["snr_db"], 2),
                "detectable_snr5": r["detectable_snr5"],
                "detectable_snr0": r["detectable_snr0"],
            })
    return rows


# ---------------------------------------------------------------------------
# U3: IR proximity sensor (internal IR LED + photodiode)
# ---------------------------------------------------------------------------
@dataclass
class IRProximityLink:
    tx_power_w: float         # IR LED optical power, W
    wavelength_nm: float      # IR wavelength, nm (typically 850-940)
    distance_m: float         # separation, m
    receiver_area_m2: float   # photodiode area, m^2
    fabric_attenuation_db: float # pocket fabric attenuation, dB
    photodiode_noise_a: float # photodiode noise current, A/sqrt(Hz)


def ir_proximity_received_power(link: IRProximityLink) -> Dict[str, float]:
    """
    IR LED emits light, photodiode detects. Through pocket fabric:
        Power falls as 1/(4*pi*r^2) (geometric spreading)
        Fabric attenuation: exponential in dB
    """
    r = max(link.distance_m, 0.01)

    # Geometric spreading (isotropic approximation, though LED is directional)
    # Assume LED has some directionality: effective solid angle ~ 0.1 sr
    solid_angle = 0.1  # sr, typical LED emission pattern
    irradiance = link.tx_power_w / (solid_angle * r * r) if r > 0 else 0.0

    # Received power on photodiode
    rx_power_w = irradiance * link.receiver_area_m2

    # Fabric attenuation (pocket blocks most IR)
    fabric_factor = 10.0 ** (-link.fabric_attenuation_db / 10.0)
    rx_power_w *= fabric_factor

    # Convert to current (responsivity ~0.5 A/W at 850 nm)
    responsivity = 0.5  # A/W
    rx_current_a = rx_power_w * responsivity

    # Noise
    noise_a = link.photodiode_noise_a

    snr = rx_current_a / noise_a if noise_a > 0 else float("inf")
    snr_db = 20.0 * math.log10(snr) if snr > 0 else float("-inf")

    return {
        "irradiance_w_m2": irradiance,
        "rx_power_w": rx_power_w,
        "rx_current_a": rx_current_a,
        "noise_a": noise_a,
        "snr_db": snr_db,
        "detectable_snr5": snr_db >= 5.0,
        "detectable_snr0": snr_db >= 0.0,
    }


def ir_proximity_sweep() -> List[dict]:
    """IR proximity: SNR vs distance with fabric attenuation."""
    rows: List[dict] = []
    # IR LED power: typical proximity sensor LED ~1-10 mW
    tx_power_w = 0.005  # 5 mW
    receiver_area_m2 = 1e-6  # 1 mm^2 photodiode
    photodiode_noise_a = 1e-12  # 1 pA/sqrt(Hz) (optimistic)

    for fabric_db in (0.0, 10.0, 20.0, 30.0):  # no pocket, thin, thick, denim
        for d_m in (0.01, 0.05, 0.1, 0.2, 0.5, 1.0):
            link = IRProximityLink(
                tx_power_w=tx_power_w, wavelength_nm=850.0,
                distance_m=d_m, receiver_area_m2=receiver_area_m2,
                fabric_attenuation_db=fabric_db,
                photodiode_noise_a=photodiode_noise_a,
            )
            r = ir_proximity_received_power(link)
            rows.append({
                "fabric_db": fabric_db, "distance_m": d_m, "distance_cm": d_m * 100,
                "tx_power_mw": tx_power_w * 1000,
                "rx_power_w": r["rx_power_w"],
                "rx_current_ua": r["rx_current_a"] * 1e6,
                "noise_ua": r["noise_a"] * 1e6,
                "snr_db": round(r["snr_db"], 2),
                "detectable_snr5": r["detectable_snr5"],
                "detectable_snr0": r["detectable_snr0"],
            })
    return rows


# ---------------------------------------------------------------------------
# Utility functions (local copies)
# ---------------------------------------------------------------------------
def thermal_noise_dbm(bandwidth_hz: float) -> float:
    noise_w = K_BOLTZMANN * TEMP_K * bandwidth_hz
    return 10.0 * math.log10(noise_w) + 30.0


# ---------------------------------------------------------------------------
# U4: UWB internal chip (modern phones)
# ---------------------------------------------------------------------------
@dataclass
class UWBLink:
    tx_power_dbm: float       # UWB transmit power, dBm
    frequency_ghz: float      # center frequency, GHz
    bandwidth_ghz: float      # channel bandwidth, GHz
    distance_m: float         # separation, m
    rx_sensitivity_dbm: float # receiver sensitivity, dBm
    antenna_gain_dbi: float   # antenna gain, dBi


def uwb_link_budget(link: UWBLink) -> Dict[str, float]:
    """Friis path loss for UWB at short range."""
    f_hz = link.frequency_ghz * 1e9
    lam = C_MPS / f_hz
    fspl = 20.0 * math.log10(4.0 * math.pi * link.distance_m / lam)
    eirp_dbm = link.tx_power_dbm + link.antenna_gain_dbi
    rx_power_dbm = eirp_dbm + link.antenna_gain_dbi - fspl
    snr_db = rx_power_dbm - link.rx_sensitivity_dbm

    # Shannon capacity
    noise_dbm = thermal_noise_dbm(link.bandwidth_ghz * 1e9)
    snr_lin = 10.0 ** (snr_db / 10.0)
    capacity = link.bandwidth_ghz * 1e9 * math.log2(1.0 + snr_lin)

    return {
        "fspl_db": fspl,
        "eirp_dbm": eirp_dbm,
        "rx_power_dbm": rx_power_dbm,
        "snr_db": snr_db,
        "capacity_bps": capacity,
        "capacity_mbps": capacity / 1e6,
        "detectable": rx_power_dbm >= link.rx_sensitivity_dbm,
    }


def uwb_sweep() -> List[dict]:
    """UWB: range and capacity vs distance."""
    rows: List[dict] = []
    # UWB specs: channel 5 (6.4896 GHz), 499.2 MHz bandwidth
    # Tx power: ~ -41.3 dBm/MHz (FCC limit), integrated ~ -20 dBm over 500 MHz
    # But modern phone UWB: ~ -10 to -20 dBm total
    tx_power_dbm = -10.0  # optimistic phone UWB
    rx_sensitivity_dbm = -90.0  # typical UWB receiver sensitivity
    bandwidth_ghz = 0.5  # 500 MHz channel

    for f_ghz in (4.0, 6.5, 8.0):
        for d_m in (0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 3.0, 10.0):
            link = UWBLink(
                tx_power_dbm=tx_power_dbm, frequency_ghz=f_ghz,
                bandwidth_ghz=bandwidth_ghz, distance_m=d_m,
                rx_sensitivity_dbm=rx_sensitivity_dbm,
                antenna_gain_dbi=0.0,
            )
            r = uwb_link_budget(link)
            rows.append({
                "frequency_ghz": f_ghz, "distance_m": d_m, "distance_cm": d_m * 100,
                "tx_power_dbm": tx_power_dbm,
                "fspl_db": round(r["fspl_db"], 1),
                "rx_power_dbm": round(r["rx_power_dbm"], 2),
                "snr_db": round(r["snr_db"], 2),
                "capacity_mbps": round(r["capacity_mbps"], 2),
                "detectable": r["detectable"],
            })
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    out = {
        "constants": {
            "MU0_H_per_m": MU0,
            "EPS0_F_per_m": EPS0,
            "K_BOLTZMANN": K_BOLTZMANN,
            "TEMP_K": TEMP_K,
            "C_MPS": C_MPS,
        },
        "u1_body_vibration": vibration_sweep(),
        "u2_electrostatic": electrostatic_sweep(),
        "u3_ir_proximity": ir_proximity_sweep(),
        "u4_uwb": uwb_sweep(),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
