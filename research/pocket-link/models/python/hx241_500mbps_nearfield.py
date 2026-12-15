"""
hx241_500mbps_nearfield.py
==========================
Near-field magnetic induction (LRA voice coil -> 3-axis magnetometer)
analysis at the exact HX-241 targets:

  * Direct range per hop:       >= 1,000 km
  * Throughput:                 ~500 Mbps
  * One-way latency:            < 20 ms target, 50 ms max

Mechanism: time-varying current in the phone's LRA (Linear Resonant
Actuator) voice coil produces an oscillating near-field magnetic dipole
field, sampled by the receiver phone's 3-axis MEMS magnetometer. This is
the car-key / passive-keyless-entry (PKE) field-interaction analogy:
automotive PKE uses a 125 kHz LF magnetic near field to wake a passive
transponder in the key fob at ~0.3–1 m range. The same physics bounds a
phone-to-phone magnetic link.

On-axis field of a small loop (magnetic dipole):
    B = mu0 * N * I * R^2 / (2 (R^2 + d^2)^(3/2))   [tesla]
For d >> R: B ~ mu0 * N * I * pi * R^2 / (2 d^3)  ->  1/d^3 decay

Detection threshold: magnetometer noise floor 0.15–0.19 µT (AK0991x /
BMM350 / AK09940A). Reliable detection requires B > ~5x noise (~1 µT
reference used conservatively).

Latency: one symbol per magnetometer ODR sample. Symbol rate bounded by
ODR/2 (Nyquist). Best-case smartphone magnetometer ODR: ~2,500 Hz
(AK09940A, rare); common phones: 100 Hz (AK0991x) or 400 Hz (BMM350).
Throughput ceiling ~ ODR * bits/symbol * axes * channels — far below
500 Mbps regardless of range.

All constants legitimate; parameters swept, not tuned. NUMERICAL
PREDICTION only — not hardware measurement.

Citations:
- Biot-Savart small-loop field: standard EM theory
- Smartphone magnetometer verification (~0.1 µT): FizziQ; IOP MST
  10.1088/1361-6552/aa83e3
- Magnetometer specs: AK0991x (0.15 µT/LSB, 100 Hz), BMM350 (190 nT,
  400 Hz), AK09940A (40 nT, 2.5 kHz) — AKM/Bosch datasheets
- Automotive PKE 125 kHz LF magnetic + 3-axis magnetometer — Microchip
  application note
- MagneComm / MagneComm+ / Pulse: magnetometer NFMI 10 cm / 44–110 bps
  (MobiCom'17, IEEE TMC 2023, Ubicomp'14)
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
C_MPS = 299_792_458.0          # speed of light, m/s
MU0 = 4.0e-7 * math.pi         # vacuum permeability, H/m
TARGET_RANGE_KM = 1_000.0
TARGET_CAPACITY_BPS = 500e6    # 500 Mbps
TARGET_LATENCY_MAX_MS = 50.0   # one-way max

# Magnetometer noise floors (documented, datasheet values)
MAG_NOISE_UT = {
    "AK0991x": 0.15,   # µT rms, ~100 Hz ODR (common phone)
    "BMM350":  0.19,   # µT rms, ~400 Hz ODR
    "AK09940A": 0.04,  # µT rms (40 nT), ~2500 Hz ODR (rare)
}
DETECTION_FLOOR_UT = 1.0   # conservative reference floor, µT


@dataclass
class CoilParams:
    n_turns: int
    radius_m: float
    current_a: float
    frequency_hz: float


@dataclass
class NearFieldResult:
    distance_m: float
    distance_km: float
    b_tesla: float
    b_ut: float
    attenuation_db_vs_1ut: float
    detectable_above_1ut: bool
    snr_vs_best_magnetometer: float
    coil: dict
    # Throughput bound at this distance (symbol rate limited by magnetometer ODR)
    max_throughput_bps: float
    meets_range: bool
    meets_capacity: bool
    all_targets_met: bool


# ---------------------------------------------------------------------------
# Core computations
# ---------------------------------------------------------------------------
def near_field_b_tesla(d_m: float, coil: CoilParams) -> float:
    """Exact on-axis magnetic field of a small loop (Biot-Savart):
    B = mu0 * N * I * R^2 / (2 (R^2 + d^2)^(3/2))."""
    r = coil.radius_m
    return (MU0 * coil.n_turns * coil.current_a * r * r /
            (2.0 * (r * r + d_m * d_m) ** 1.5))


def dipole_approx_b_tesla(d_m: float, coil: CoilParams) -> float:
    """Far near-field (d >> R): B ~ mu0 * N * I * pi * R^2 / (2 d^3)."""
    return (MU0 * coil.n_turns * coil.current_a * math.pi *
            coil.radius_m ** 2 / (2.0 * d_m ** 3))


def evaluate_nearest_field(d_m: float, coil: CoilParams,
                           magnetometer: str = "BMM350") -> NearFieldResult:
    b = near_field_b_tesla(d_m, coil)
    b_ut = b * 1e6
    ref = DETECTION_FLOOR_UT * 1e-6
    att_db = 20.0 * math.log10(b / ref) if b > 0 else float("-inf")
    noise_ut = MAG_NOISE_UT.get(magnetometer, 0.19)
    snr_db = 20.0 * math.log10(b_ut / noise_ut) if b_ut > 0 else float("-inf")
    detectable = b_ut >= DETECTION_FLOOR_UT

    # Throughput bound: one symbol per 2 samples (Nyquist), OAKS9940A best case
    odr_hz = {"AK0991x": 100.0, "BMM350": 400.0, "AK09940A": 2500.0}[
        magnetometer]
    # Generous: 8 bits/symbol (256-QAM), 3 axes, 1 channel
    max_throughput_bps = (odr_hz / 2.0) * 8.0 * 3.0

    meets_range = detectable and d_m <= TARGET_RANGE_KM * 1000.0
    meets_capacity = max_throughput_bps >= TARGET_CAPACITY_BPS
    all_met = meets_range and meets_capacity

    return NearFieldResult(
        distance_m=d_m,
        distance_km=d_m / 1000.0,
        b_tesla=b,
        b_ut=b_ut,
        attenuation_db_vs_1ut=round(att_db, 2),
        detectable_above_1ut=detectable,
        snr_vs_best_magnetometer=round(snr_db, 2),
        coil={"n_turns": coil.n_turns, "radius_mm": coil.radius_m * 1000,
              "current_ma": coil.current_a * 1000,
              "frequency_hz": coil.frequency_hz},
        max_throughput_bps=round(max_throughput_bps, 2),
        meets_range=meets_range,
        meets_capacity=meets_capacity,
        all_targets_met=all_met,
    )


def max_detectable_range(coil: CoilParams,
                         magnetometer: str = "BMM350",
                         floor_ut: float = DETECTION_FLOOR_UT,
                         d_lo_m: float = 1e-4, d_hi_m: float = 100.0,
                         iters: int = 60) -> float:
    """Bisection: max distance where B >= detection floor."""

    def b_ut_at(d_m: float) -> float:
        return near_field_b_tesla(d_m, coil) * 1e6

    if b_ut_at(d_lo_m) < floor_ut:
        return 0.0
    lo, hi = d_lo_m, d_hi_m
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        if b_ut_at(mid) >= floor_ut:
            lo = mid
        else:
            hi = mid
    return lo


# ---------------------------------------------------------------------------
# Sweep drivers
# ---------------------------------------------------------------------------
def sweep_distance_near_field() -> List[dict]:
    """B-field vs distance for representative coil; 1 cm to 1,000 km."""
    rows: List[dict] = []
    coil = CoilParams(n_turns=100, radius_m=6.0e-3, current_a=0.2,
                      frequency_hz=180.0)  # nominal phone LRA estimate
    dists_m = (0.01, 0.03, 0.05, 0.1, 0.21, 0.5, 1.0, 10.0, 100.0,
               1000.0, 1e4, 1e5, 1e6)  # up to 1,000 km
    for mag in ("AK0991x", "BMM350", "AK09940A"):
        for d in dists_m:
            r = evaluate_nearest_field(d, coil, magnetometer=mag)
            rows.append({
                "magnetometer": mag,
                "distance_m": d,
                "distance_km": d / 1000.0,
                "b_ut": round(r.b_ut, 6),
                "attenuation_db_vs_1ut": r.attenuation_db_vs_1ut,
                "detectable_above_1ut": r.detectable_above_1ut,
                "snr_db": r.snr_vs_best_magnetometer,
                "max_throughput_bps": r.max_throughput_bps,
                "meets_range": r.meets_range,
                "meets_capacity": r.meets_capacity,
                "all_targets_met": r.all_targets_met,
                "coil": r.coil,
            })
    return rows


def sweep_coil_parameters_at_1000km() -> List[dict]:
    """All coil parameter combinations at d = 1,000 km: none detectable."""
    rows: List[dict] = []
    d_m = TARGET_RANGE_KM * 1000.0
    n_turns_list = (50, 100, 200, 500)
    radius_mm_list = (3.0, 6.0, 10.0, 20.0)
    current_ma_list = (100.0, 200.0, 400.0, 1000.0)
    for n in n_turns_list:
        for r_mm in radius_mm_list:
            for i_ma in current_ma_list:
                coil = CoilParams(n_turns=n, radius_m=r_mm / 1000.0,
                                  current_a=i_ma / 1000.0,
                                  frequency_hz=180.0)
                res = evaluate_nearest_field(d_m, coil, "BMM350")
                rows.append({
                    "n_turns": n, "coil_radius_mm": r_mm,
                    "current_ma": i_ma, "frequency_hz": 180.0,
                    "distance_km": TARGET_RANGE_KM,
                    "b_ut": round(res.b_ut, 3),
                    "attenuation_db_vs_1ut": res.attenuation_db_vs_1ut,
                    "detectable_above_1ut": res.detectable_above_1ut,
                    "snr_db": res.snr_vs_best_magnetometer,
                    "meets_range": res.meets_range,
                    "meets_capacity": res.meets_capacity,
                    "all_targets_met": res.all_targets_met,
                })
    return rows


def max_range_table() -> List[dict]:
    """Max detectable range for representative coils (best magnetometer)."""
    rows: List[dict] = []
    coils = [
        ("nominal", 100, 6.0e-3, 0.2),
        ("optimistic", 200, 1e-2, 0.4),
        ("aggressive", 500, 2e-2, 1.0),
    ]
    for name, n, r, i in coils:
        coil = CoilParams(n_turns=n, radius_m=r, current_a=i,
                          frequency_hz=180.0)
        max_r = max_detectable_range(coil, "AK09940A")
        rows.append({
            "coil": name, "n_turns": n, "radius_mm": r * 1000,
            "current_ma": i * 1000, "magnetometer": "AK09940A (best case)",
            "max_detectable_range_m": round(max_r, 4),
            "max_detectable_range_km": round(max_r / 1000.0, 6),
            "vs_1000km_factor": round(TARGET_RANGE_KM * 1000.0 / max_r, 2)
            if max_r > 0 else None,
        })
    return rows


def car_key_pke_analogy() -> dict:
    """
    Car-key / PKE field-interaction analogy.

    Automotive passive keyless entry: car transmits 125 kHz LF magnetic
    near field; key fob contains a passive LC transponder that resonates
    and replies via UHF (~315/433 MHz) RF. Range ~0.3–1 m (LF wake-up)
    because:
      - 125 kHz wavelength = 2.4 km -> electrically tiny antenna
      - Magnetic dipole 1/d^3 decay
      - Passive transponder couples only within ~1 wavelength/100
    Applied to phone-to-phone: phone A's LRA coil (LF, ~135-235 Hz
    mechanical resonance, but can be driven electrically at higher LF)
    -> phone B magnetometer. Same 1/d^3 physics. Range bounded to
    centimeter-to-meter, NOT km. The PKE analogy confirms: magnetic
    near-field is a proximity technology, not a network medium.
    """
    f_lf = 125e3  # 125 kHz automotive PKE LF carrier
    lam = C_MPS / f_lf
    # Coupling coefficient for two coaxial loops: k ~ R^2 / (R^2 + d^2)^(3/2)
    # normalized; significant coupling only when d ~ coil size.
    coil_r_m = 0.05  # 5 cm effective loop (car/PKE scale, generous for phone)
    dists_m = (0.01, 0.1, 0.3, 1.0, 10.0, 100.0, 1000.0, 1e6)
    coupling = {}
    for d in dists_m:
        # Normalized mutual coupling ~ (R^2)/(R^2+d^2)^(3/2) * const
        k = (coil_r_m ** 2) / ((coil_r_m ** 2 + d ** 2) ** 1.5)
        coupling[str(d)] = round(k, 6)
    return {
        "analogy": "automotive PKE 125 kHz LF magnetic wake-up",
        "lf_wavelength_m": round(lam, 2),
        "note": "PKE range ~0.3-1 m because LF magnetic near-field coupling "
                "decays 1/d^3 and is significant only near coil scale",
        "normalized_coupling_vs_distance": coupling,
        "conclusion": "car-key/PKE analogy confirms magnetic near-field is "
                      "cm-to-meter, not km-scale; cannot meet 1000 km target",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    out = {
        "constants": {
            "c_mps": C_MPS,
            "mu0": MU0,
            "detection_floor_ut": DETECTION_FLOOR_UT,
            "magnetometer_noise_ut": MAG_NOISE_UT,
            "target_range_km": TARGET_RANGE_KM,
            "target_capacity_bps": TARGET_CAPACITY_BPS,
            "target_latency_max_ms": TARGET_LATENCY_MAX_MS,
        },
        "targets": {
            "range_km": TARGET_RANGE_KM,
            "capacity_bps": TARGET_CAPACITY_BPS,
            "latency_max_ms": TARGET_LATENCY_MAX_MS,
        },
        "sweep_distance_near_field": sweep_distance_near_field(),
        "sweep_coil_parameters_1000km": sweep_coil_parameters_at_1000km(),
        "max_range_table": max_range_table(),
        "car_key_pke_analogy": car_key_pke_analogy(),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
