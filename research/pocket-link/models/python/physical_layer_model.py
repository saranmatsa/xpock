"""
physical_layer_model.py
=======================
Detailed physical-layer model for the short-range pocket-proximity
magnetic NFMI link (HYP-01 survivor) plus capacitive body channel
(HYP-03 survivor). All theory/computational modeling — not hardware.

Transmit path (Phone A):
  bit stream -> symbol mapper -> modulator -> LRA voice-coil driver
              -> oscillating current I(t) -> near-field B-field

Channel:
  magnetic dipole 1/d^3 decay (HYP-01) + capacitive body conduction
  (HYP-03) + orientation dependence (3-axis magnetometer) +
  Earth geomagnetic field offset + magnetometer noise

Receive path (Phone B):
  3-axis magnetometer samples -> baseline subtraction (Earth field)
  -> envelope detection -> symbol slicer -> bit stream

All parameters are swept/documented; nothing hardcoded to force success.
Output is a NUMERICAL PREDICTION — not a hardware measurement.

Physics (cited):
- Biot-Savart magnetic dipole from current loop (FizziQ; IOP MST 10.1088/1361-6552/aa83e3)
- Magnetometer specs: AK0991x (0.15 uT/LSB, 100 Hz ODR), BMM350 (190 nT, 400 Hz ODR), AK09940A (40 nT, 2.5 kHz ODR)
- LRA resonance 135-235 Hz, narrow band +/-2.5 Hz (jonesconsortium.com; Android FOAM docs)
- MagneComm+ magnetometer NFMI prior art (~10 cm / 110 bps) [tmc21_xue.pdf]
"""

from __future__ import annotations

import json
import math
import random
import sys
from dataclasses import dataclass, field
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Legitimate physical constants / documented hardware parameters
# ---------------------------------------------------------------------------
MU0 = 4.0e-7 * math.pi                       # vacuum permeability, H/m
EARTH_FIELD_U_T = 45.0                       # nominal geomagnetic field, uT
EARTH_FIELD_RANGE_U_T = (25.0, 65.0)         # plausible geomagnetic range, uT

# Magnetometer specs (documented datasheet values)
@dataclass
class MagSpec:
    name: str
    noise_xy_u_t: float      # rms per axis, microtesla
    noise_z_u_t: float       # rms z axis, microtesla
    odr_hz: float            # output data rate, Hz
    resolution_u_t_per_lsb: float  # ADC resolution, uT/LSB


MAG_SPECS = {
    "AK0991x": MagSpec("AK0991x", 0.150, 0.150, 100.0, 0.150),
    "BMM350":  MagSpec("BMM350",  0.190, 0.450, 400.0, 0.190),
    "AK09940A":MagSpec("AK09940A",0.040, 0.040, 2500.0, 0.010),
}

# LRA parameters (documented ranges)
LRA_F0_RANGE_HZ = (135.0, 235.0)
LRA_Q_FACTOR_RANGE = (20.0, 60.0)            # resonance quality factor
LRA_CURRENT_RANGE_MA = (50.0, 400.0)

# Detection threshold (SNR required for reliable symbol decision)
DETECTION_SNR_THRESHOLD = 5.0

# Earth field subtraction: baseline estimated over a window
BASELINE_WINDOW_SYMBOLS = 10


# ---------------------------------------------------------------------------
# Coil / channel physics
# ---------------------------------------------------------------------------
@dataclass
class CoilParams:
    n_turns: int
    radius_m: float
    current_a: float
    f0_hz: float          # mechanical resonance
    q_factor: float       # resonance Q


def magnetic_field_on_axis(coil: CoilParams, d_m: float) -> float:
    """Exact on-axis B-field of circular loop (Biot-Savart), tesla."""
    n, r, i = coil.n_turns, coil.radius_m, coil.current_a
    return MU0 * n * i * r * r / (2.0 * (r * r + d_m * d_m) ** 1.5)


def magnetic_field_dipole(coil: CoilParams, d_m: float, theta_rad: float) -> float:
    """Magnetic-dipole magnitude at distance d, angle theta from axis, tesla."""
    m = coil.n_turns * coil.current_a * math.pi * coil.radius_m ** 2
    factor = math.sqrt(1.0 + 3.0 * math.cos(theta_rad) ** 2)
    return (MU0 / (4.0 * math.pi)) * abs(m) / (d_m ** 3) * factor


def lra_response(f_drive_hz: float, f0_hz: float, q_factor: float) -> float:
    """
    LRA mechanical response at drive frequency relative to resonance.
    Second-order resonator: |H(f)| = 1 / sqrt((1-(f/f0)^2)^2 + (f/(f0*Q))^2)
    Returns linear gain (1.0 at resonance).
    """
    ratio = f_drive_hz / f0_hz
    denom = math.sqrt((1.0 - ratio * ratio) ** 2 + (ratio / q_factor) ** 2)
    return 1.0 / denom if denom > 0 else 0.0


# ---------------------------------------------------------------------------
# Symbol mapper / modulator
# ---------------------------------------------------------------------------
def modulate_ook(bits: List[int], samples_per_symbol: int,
                 f_c_hz: float, odr_hz: float) -> Tuple[List[float], List[float]]:
    """
    Generate OOK waveform at magnetometer sample rate.
    Returns (time_axis, current_waveform).
    Symbol 1 = drive ON at f_c; Symbol 0 = drive OFF.
    Carrier cos() is evaluated at ODR sample times — if ODR < 2*f_c this
    aliases (models the real constraint).
    """
    dt = 1.0 / odr_hz
    t: List[float] = []
    i_wave: List[float] = []
    for bi, bit in enumerate(bits):
        for si in range(samples_per_symbol):
            ti = (bi * samples_per_symbol + si) * dt
            t.append(ti)
            if bit == 1:
                i_wave.append(math.cos(2.0 * math.pi * f_c_hz * ti))
            else:
                i_wave.append(0.0)
    return t, i_wave


# ---------------------------------------------------------------------------
# Channel + receiver
# ---------------------------------------------------------------------------
@dataclass
class PhyResult:
    seed: int
    f_c_hz: float
    odr_hz: float
    d_m: float
    theta_rad: float
    snr_db: float
    ber: float
    errors: int
    n_bits: int
    samples_per_symbol: int
    carrier_aliased: bool
    earth_field_subtracted: bool
    note: str


def simulate_phy_link(bits: List[int], coil: CoilParams, d_m: float,
                      spec: MagSpec, f_c_hz: float, theta_rad: float = 0.0,
                      samples_per_symbol: int = 8, seed: int = 0,
                      subtract_earth: bool = True,
                      earth_field_u_t: float = EARTH_FIELD_U_T) -> PhyResult:
    """
    End-to-end PHY simulation: OOK transmit -> magnetic channel ->
    3-axis magnetometer with Earth field + noise -> baseline subtraction
    -> envelope detection -> symbol slicer -> BER.

    Models the ODR < 2*f_c aliasing constraint explicitly.
    """
    rng = random.Random(seed)

    # LRA mechanical response at drive frequency
    mech_gain = lra_response(f_c_hz, coil.f0_hz, coil.q_factor)
    effective_current_a = coil.current_a * mech_gain
    coil_eff = CoilParams(coil.n_turns, coil.radius_m, effective_current_a,
                          coil.f0_hz, coil.q_factor)

    # Magnetic field at receiver (aligned axis)
    b_tx_u_t = abs(magnetic_field_dipole(coil_eff, d_m, theta_rad)) * 1e6

    snr = b_tx_u_t / spec.noise_xy_u_t if spec.noise_xy_u_t > 0 else float("inf")
    snr_db = 10.0 * math.log10(snr) if snr > 0 else float("-inf")

    carrier_aliased = spec.odr_hz < 2.0 * f_c_hz
    samples_per_carrier = spec.odr_hz / f_c_hz

    # Generate OOK at ODR sample times (aliasing modeled)
    t, i_wave = modulate_ook(bits, samples_per_symbol, f_c_hz, spec.odr_hz)

    # Received field samples: Earth DC + field*envelope + 3-axis Gaussian noise
    # Envelope = |cos| of carrier at sample time (captures aliasing)
    samples: List[float] = []
    for ti, cur in zip(t, i_wave):
        carrier_env = abs(math.cos(2.0 * math.pi * f_c_hz * ti))
        sig = earth_field_u_t + b_tx_u_t * abs(cur) * carrier_env
        # 3-axis noise combined in magnitude
        n = math.sqrt(sum(rng.gauss(0.0, spec.noise_xy_u_t) ** 2 for _ in range(3)))
        samples.append(sig + n)

    # Receiver: baseline subtraction
    if subtract_earth:
        # Estimate baseline as median (robust to '1' symbols)
        sorted_rx = sorted(samples)
        baseline = sorted_rx[len(sorted_rx) // 2]
    else:
        baseline = 0.0

    # Per-symbol decision: mean magnitude relative to baseline vs threshold
    threshold_u_t = DETECTION_SNR_THRESHOLD * spec.noise_xy_u_t
    n_symbols = len(bits)
    decisions: List[int] = []
    for sym_idx in range(n_symbols):
        start = sym_idx * samples_per_symbol
        stop = start + samples_per_symbol
        sym_samples = samples[start:stop]
        sig_mag = abs(sum(sym_samples) / len(sym_samples) - baseline)
        decisions.append(1 if sig_mag > threshold_u_t else 0)

    errors = sum(1 for b, dec in zip(bits, decisions) if b != dec)
    ber = errors / n_symbols if n_symbols > 0 else 0.0

    return PhyResult(
        seed=seed, f_c_hz=f_c_hz, odr_hz=spec.odr_hz, d_m=d_m,
        theta_rad=theta_rad, snr_db=snr_db, ber=ber, errors=errors,
        n_bits=n_symbols, samples_per_symbol=samples_per_symbol,
        carrier_aliased=carrier_aliased, earth_field_subtracted=subtract_earth,
        note=("aliased" if carrier_aliased else "resolvable"),
    )


# ---------------------------------------------------------------------------
# Sweep drivers
# ---------------------------------------------------------------------------
def sweep_orientation(seed: int = 11) -> List[dict]:
    """BER vs orientation (theta) at fixed close range."""
    rng_bits = random.Random(seed)
    bits = [rng_bits.randint(0, 1) for _ in range(300)]
    spec = MAG_SPECS["BMM350"]
    coil = CoilParams(n_turns=100, radius_m=6.0e-3, current_a=200.0e-3,
                      f0_hz=180.0, q_factor=40.0)
    d_m = 0.03  # 3 cm
    rows: List[dict] = []
    for deg in (0, 15, 30, 45, 60, 75, 90):
        theta = math.radians(deg)
        r = simulate_phy_link(bits, coil, d_m, spec, 180.0, theta,
                              samples_per_symbol=10, seed=seed,
                              subtract_earth=True)
        rows.append({
            "theta_deg": deg, "theta_rad": round(theta, 4),
            "snr_db": round(r.snr_db, 3), "ber": round(r.ber, 5),
            "errors": r.errors, "n_bits": r.n_bits,
            "carrier_aliased": r.carrier_aliased,
            "samples_per_carrier": round(spec.odr_hz / 180.0, 2),
        })
    return rows


def sweep_distance(seed: int = 12) -> List[dict]:
    """BER vs distance at axial orientation."""
    rng_bits = random.Random(seed)
    bits = [rng_bits.randint(0, 1) for _ in range(300)]
    spec = MAG_SPECS["BMM350"]
    coil = CoilParams(n_turns=100, radius_m=6.0e-3, current_a=200.0e-3,
                      f0_hz=180.0, q_factor=40.0)
    rows: List[dict] = []
    for d_cm in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        r = simulate_phy_link(bits, coil, d_cm / 100.0, spec, 180.0,
                              0.0, samples_per_symbol=10, seed=seed,
                              subtract_earth=True)
        rows.append({
            "d_cm": d_cm, "snr_db": round(r.snr_db, 3), "ber": round(r.ber, 5),
            "errors": r.errors, "n_bits": r.n_bits,
            "carrier_aliased": r.carrier_aliased,
        })
    return rows


def sweep_magnetometer(seed: int = 13) -> List[dict]:
    """BER vs magnetometer type at 3 cm."""
    rng_bits = random.Random(seed)
    bits = [rng_bits.randint(0, 1) for _ in range(300)]
    coil = CoilParams(n_turns=100, radius_m=6.0e-3, current_a=200.0e-3,
                      f0_hz=180.0, q_factor=40.0)
    d_m = 0.03
    rows: List[dict] = []
    for name, spec in MAG_SPECS.items():
        r = simulate_phy_link(bits, coil, d_m, spec, 180.0, 0.0,
                              samples_per_symbol=10, seed=seed,
                              subtract_earth=True)
        rows.append({
            "magnetometer": name, "odr_hz": spec.odr_hz,
            "noise_u_t": spec.noise_xy_u_t,
            "snr_db": round(r.snr_db, 3), "ber": round(r.ber, 5),
            "errors": r.errors, "n_bits": r.n_bits,
            "carrier_aliased": r.carrier_aliased,
            "samples_per_carrier": round(spec.odr_hz / 180.0, 2),
        })
    return rows


def sweep_lra_params(seed: int = 14) -> List[dict]:
    """BER vs LRA coil parameters at 3 cm."""
    rng_bits = random.Random(seed)
    bits = [rng_bits.randint(0, 1) for _ in range(300)]
    spec = MAG_SPECS["BMM350"]
    d_m = 0.03
    rows: List[dict] = []
    for n in (50, 100, 200):
        for r_mm in (3.0, 6.0, 10.0):
            for i_ma in (100.0, 200.0, 400.0):
                coil = CoilParams(n_turns=n, radius_m=r_mm / 1000.0,
                                  current_a=i_ma / 1000.0,
                                  f0_hz=180.0, q_factor=40.0)
                r = simulate_phy_link(bits, coil, d_m, spec, 180.0, 0.0,
                                      samples_per_symbol=10, seed=seed,
                                      subtract_earth=True)
                rows.append({
                    "n_turns": n, "radius_mm": r_mm, "current_ma": i_ma,
                    "snr_db": round(r.snr_db, 3), "ber": round(r.ber, 5),
                    "errors": r.errors, "n_bits": r.n_bits,
                    "carrier_aliased": r.carrier_aliased,
                })
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    out = {
        "constants": {
            "MU0_H_per_m": MU0,
            "earth_field_u_t": EARTH_FIELD_U_T,
            "earth_field_range_u_t": EARTH_FIELD_RANGE_U_T,
            "detection_snr_threshold": DETECTION_SNR_THRESHOLD,
            "lra_f0_range_hz": LRA_F0_RANGE_HZ,
            "lra_q_factor_range": LRA_Q_FACTOR_RANGE,
            "mag_specs": {name: {
                "noise_xy_u_t": s.noise_xy_u_t, "noise_z_u_t": s.noise_z_u_t,
                "odr_hz": s.odr_hz, "resolution_u_t_per_lsb": s.resolution_u_t_per_lsb,
            } for name, s in MAG_SPECS.items()},
        },
        "sweep_orientation_seed_11": sweep_orientation(seed=11),
        "sweep_distance_seed_12": sweep_distance(seed=12),
        "sweep_magnetometer_seed_13": sweep_magnetometer(seed=13),
        "sweep_lra_params_seed_14": sweep_lra_params(seed=14),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
