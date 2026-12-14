"""
magnetic_channel_model.py
=========================
Computational model for HYP-01: magnetic near-field induction (NFMI) between
two smartphones using an LRA voice coil as transmitter and a 3-axis
magnetometer as receiver (car-key / passive keyless entry analogy).

All physical constants are legitimate, documented values. Sweep parameters
(N, R, I, d, noise, ODR) are treated as variables - none are hardcoded to
force a successful outcome. The model reports the SNR and maximum reliable
range; it does not assume communication works.

Physics
-------
Treat the LRA voice coil as N turns of mean radius R carrying current I(t).
Magnetic field on the loop axis at distance d (Biot-Savart):
    B_axis(d) = mu0 * N * I * R^2 / (2 * (R^2 + d^2)^(3/2))
General magnetic-dipole off-axis magnitude:
    |B(d)| = mu0/(4*pi) * |m|/d^3 * sqrt(1 + 3 cos^2 theta),  m = N*I*pi*R^2
theta = 0 (axial) -> factor 2; theta = 90 deg (equatorial) -> factor 1.

Receiver: 3-axis magnetometer with noise-equivalent field B_noise (rms per
axis). Earth's geomagnetic field B_earth (~25-65 uT) is a large DC offset;
baseline subtraction removes it. A symbol is detected if post-subtraction
|B_sig| > k * B_noise (detection threshold k).

SNR(d) = |B_tx(d)| / B_noise. Communication requires SNR > threshold over a
symbol duration. Symbol rate bounded by magnetometer ODR (Nyquist).

This model produces NUMERICAL PREDICTIONS ONLY. A successful simulation is
NOT proof of physical operation on real phones.
"""

from __future__ import annotations

import json
import math
import random
import sys
from dataclasses import dataclass, asdict
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Legitimate physical constants (not tuned to force success)
# ---------------------------------------------------------------------------
MU0 = 4.0e-7 * math.pi            # vacuum permeability, H/m (exact by definition pre-2019; ~exact)
EARTH_FIELD_U_T = 45.0            # nominal geomagnetic field magnitude, microtesla (mid-latitude typical)
EARTH_FIELD_RANGE_U_T = (25.0, 65.0)  # plausible geomagnetic range, microtesla

# Magnetometer noise-equivalent fields (rms per axis), microtesla.
# Documented datasheet values, not tuned.
B_NOISE_BMM350_XY_U_T = 0.190     # Bosch BMM350 x/y axis, 190 nT rms
B_NOISE_BMM350_Z_U_T  = 0.450     # Bosch BMM350 z axis, 450 nT rms
B_NOISE_AK0991X_U_T   = 0.150     # AKM AK0991x: 0.15 uT/LSB (16-bit), treat as noise floor
B_NOISE_AK09940A_U_T  = 0.040     # AKM AK09940A low-noise mode, 40 nT rms

# LRA / actuator parameter ranges (documented, not tuned).
# X-axis LRA: mass 3-5.8 g, 1.4-1.9 Gpp @ 2 Vrms, f0 135-180 Hz.
# Z-axis LRA: 0.8-1.5 g, f0 205-235 Hz.
# Coil turn count and radius are NOT publicly specified for phone LRAs;
# they are swept over plausible engineering ranges.
LRA_F0_RANGE_HZ = (135.0, 235.0)
LRA_CURRENT_RANGE_MA = (50.0, 400.0)   # plausible drive current through voice coil, swept

# Detection threshold (SNR required for reliable symbol decision), dimensionless.
DETECTION_SNR_THRESHOLD = 5.0

# Symbol-rate bound: Nyquist, symbol rate < ODR/2.
# Modulation: on/off keying of LRA drive at/near resonance.


@dataclass
class CoilParams:
    n_turns: int
    radius_m: float
    current_a: float


@dataclass
class MagnetometerSpec:
    name: str
    noise_xy_u_t: float
    noise_z_u_t: float
    odr_hz: float


# ---------------------------------------------------------------------------
# Field computation
# ---------------------------------------------------------------------------
def field_on_axis(coil: CoilParams, d_m: float) -> float:
    """Magnetic field on the loop axis at distance d (tesla)."""
    n, r, i = coil.n_turns, coil.radius_m, coil.current_a
    return MU0 * n * i * r * r / (2.0 * (r * r + d_m * d_m) ** 1.5)


def field_dipole(coil: CoilParams, d_m: float, theta_rad: float) -> float:
    """General magnetic-dipole magnitude at distance d, angle theta from axis (tesla)."""
    m = coil.n_turns * coil.current_a * math.pi * coil.radius_m ** 2  # magnetic moment, A*m^2
    factor = math.sqrt(1.0 + 3.0 * math.cos(theta_rad) ** 2)
    return (MU0 / (4.0 * math.pi)) * abs(m) / (d_m ** 3) * factor


def field_3axis(coil: CoilParams, d_m: float, theta_rad: float) -> Tuple[float, float, float]:
    """Approximate 3-axis field components at the receiver.
    Decompose dipole field into axial (parallel to coil axis) and radial parts.
    Returns (B_axial_component, B_radial_component, B_total) in tesla.
    """
    b_total = field_dipole(coil, d_m, theta_rad)
    # Project onto axis-aligned receiver axes: B_parallel along coil axis,
    # B_perp perpendicular. For a receiver aligned arbitrarily, total is what
    # matters after magnitude computation; here we return a representative
    # split so the 3-axis magnitude can be formed.
    b_parallel = b_total * math.cos(theta_rad)
    b_perp = b_total * math.sin(theta_rad)
    return b_parallel, b_perp, b_total


# ---------------------------------------------------------------------------
# SNR and range analysis
# ---------------------------------------------------------------------------
@dataclass
class LinkResult:
    d_m: float
    n_turns: int
    radius_m: float
    current_a: float
    b_tx_u_t: float          # transmitted field at receiver, microtesla
    b_noise_u_t: float       # magnetometer noise floor, microtesla
    snr: float               # |B_tx| / B_noise
    detectable: bool         # snr >= threshold
    theta_rad: float
    symbol_rate_max_bps: float  # Nyquist bound ODR/2


def compute_link(coil: CoilParams, d_m: float, spec: MagnetometerSpec,
                 theta_rad: float = 0.0, use_dipole: bool = True,
                 noise_axis: str = "xy") -> LinkResult:
    """Compute received field, SNR, detectability at one link point."""
    if use_dipole:
        b_tx_t = field_dipole(coil, d_m, theta_rad)
    else:
        b_tx_t = field_on_axis(coil, d_m)
    b_tx_u_t = abs(b_tx_t) * 1e6

    if noise_axis == "z":
        b_noise_u_t = spec.noise_z_u_t
    else:
        b_noise_u_t = spec.noise_xy_u_t

    snr = b_tx_u_t / b_noise_u_t if b_noise_u_t > 0 else float("inf")
    detectable = snr >= DETECTION_SNR_THRESHOLD
    symbol_rate_max_bps = spec.odr_hz / 2.0

    return LinkResult(
        d_m=d_m, n_turns=coil.n_turns, radius_m=coil.radius_m,
        current_a=coil.current_a, b_tx_u_t=b_tx_u_t,
        b_noise_u_t=b_noise_u_t, snr=snr, detectable=detectable,
        theta_rad=theta_rad, symbol_rate_max_bps=symbol_rate_max_bps,
    )


def max_reliable_range(coil: CoilParams, spec: MagnetometerSpec,
                       d_lo_m: float = 0.01, d_hi_m: float = 0.50,
                       theta_rad: float = 0.0, n_steps: int = 400,
                       noise_axis: str = "xy") -> Tuple[float, List[LinkResult]]:
    """Bisection-ish sweep: find largest d where SNR >= threshold."""
    results: List[LinkResult] = []
    best_d = 0.0
    for i in range(n_steps + 1):
        d = d_lo_m + (d_hi_m - d_lo_m) * i / n_steps
        r = compute_link(coil, d, spec, theta_rad=theta_rad, noise_axis=noise_axis)
        results.append(r)
        if r.detectable:
            best_d = d
    return best_d, results


# ---------------------------------------------------------------------------
# OOK bit-transmission simulation (numerical, with Earth field + noise)
# ---------------------------------------------------------------------------
@dataclass
class OokResult:
    seed: int
    n_bits: int
    snr_db: float
    errors: int
    ber: float
    samples_per_symbol: int
    odr_hz: float
    note: str


def simulate_ook_transmission(bits: List[int], coil: CoilParams, d_m: float,
                              spec: MagnetometerSpec, theta_rad: float = 0.0,
                              samples_per_symbol: int = 8,
                              seed: int = 0,
                              subtract_baseline: bool = True,
                              earth_field_u_t: float = EARTH_FIELD_U_T) -> OokResult:
    """Simulate OOK transmission over the magnetic channel.

    Model per sample:
        B_meas[t] = B_earth (DC offset, 3-axis) + B_tx(d) * symbol[t] + noise[t]
    Receiver:
        1. baseline = mean(B_meas) over a preamble / running estimate
        2. B_sig = B_meas - baseline
        3. decision: |B_sig| > k * B_noise -> '1', else '0'

    This is a NUMERICAL SIMULATION of the channel, not a measurement on real
    hardware. Earth field offset is included to test baseline subtraction.
    """
    import random
    rng = random.Random(seed)

    b_tx_u_t = abs(field_dipole(coil, d_m, theta_rad)) * 1e6
    b_noise_u_t = spec.noise_xy_u_t
    snr = b_tx_u_t / b_noise_u_t if b_noise_u_t > 0 else float("inf")
    snr_db = 10.0 * math.log10(snr) if snr > 0 else float("-inf")

    # Earth field as a 3-axis vector of fixed magnitude; we only model the
    # axis aligned with the coil for the transmitted component, plus offset.
    b_earth_u_t = earth_field_u_t

    # Build transmitted waveform: symbol 1 = drive ON (field present), 0 = off.
    tx_samples: List[float] = []
    for bit in bits:
        level = b_tx_u_t if bit == 1 else 0.0
        tx_samples.extend([level] * samples_per_symbol)

    n_symbols = len(bits)
    n_samples = len(tx_samples)

    # Received samples with Earth offset + Gaussian noise per axis (use xy noise).
    received: List[float] = []
    for s in tx_samples:
        noise = rng.gauss(0.0, b_noise_u_t)
        received.append(b_earth_u_t + s + noise)

    # Receiver: baseline subtraction (estimate Earth field from samples assumed
    # to include '0' symbols; here use the known minimum-running baseline for
    # the idealized case, and a separate 'pessimistic' no-subtraction case).
    if subtract_baseline:
        # Estimate baseline as median of received (robust to '1' symbols).
        sorted_rx = sorted(received)
        baseline = sorted_rx[n_samples // 2]
    else:
        baseline = 0.0

    decisions: List[int] = []
    threshold_u_t = DETECTION_SNR_THRESHOLD * b_noise_u_t
    # Decode PER SYMBOL: group `samples_per_symbol` received samples, take the
    # mean magnitude relative to baseline, compare to threshold.
    for sym_idx in range(n_symbols):
        start = sym_idx * samples_per_symbol
        stop = start + samples_per_symbol
        sym_samples = received[start:stop]
        sig_mag = abs(sum(sym_samples) / len(sym_samples) - baseline)
        decisions.append(1 if sig_mag > threshold_u_t else 0)

    errors = sum(1 for b, dec in zip(bits, decisions) if b != dec)
    ber = errors / n_symbols if n_symbols > 0 else 0.0

    return OokResult(
        seed=seed, n_bits=n_symbols, snr_db=snr_db, errors=errors, ber=ber,
        samples_per_symbol=samples_per_symbol, odr_hz=spec.odr_hz,
        note=("baseline-subtracted" if subtract_baseline else "no-baseline"),
    )


# ---------------------------------------------------------------------------
# Sweep drivers
# ---------------------------------------------------------------------------
def sweep_range_table() -> List[dict]:
    """Sweep coil current, turns, radius, distance; report detectability."""
    specs = {
        "BMM350": MagnetometerSpec("BMM350", B_NOISE_BMM350_XY_U_T,
                                   B_NOISE_BMM350_Z_U_T, 400.0),
        "AK0991x": MagnetometerSpec("AK0991x", B_NOISE_AK0991X_U_T,
                                    B_NOISE_AK0991X_U_T, 100.0),
        "AK09940A": MagnetometerSpec("AK09940A", B_NOISE_AK09940A_U_T,
                                     B_NOISE_AK09940A_U_T, 2500.0),
    }
    rows: List[dict] = []
    for spec_name, spec in specs.items():
        for n in (50, 100, 200):
            for r_mm in (3.0, 6.0, 10.0):
                r = r_mm / 1000.0
                for i_ma in (100.0, 200.0, 400.0):
                    coil = CoilParams(n_turns=n, radius_m=r, current_a=i_ma / 1000.0)
                    best_d, _ = max_reliable_range(coil, spec,
                                                   d_lo_m=0.01, d_hi_m=0.20,
                                                   theta_rad=0.0, n_steps=200,
                                                   noise_axis="xy")
                    rows.append({
                        "magnetometer": spec_name,
                        "odr_hz": spec.odr_hz,
                        "noise_xy_u_t": spec.noise_xy_u_t,
                        "n_turns": n,
                        "radius_mm": r_mm * 1000.0,
                        "current_ma": i_ma,
                        "max_reliable_range_m": round(best_d, 4),
                        "snr_at_1cm": None,  # filled below
                    })
                    # SNR at 1 cm for the same config
                    lr = compute_link(coil, 0.01, spec, theta_rad=0.0, noise_axis="xy")
                    rows[-1]["snr_at_1cm"] = round(lr.snr, 3)
                    rows[-1]["b_tx_u_t_at_1cm"] = round(lr.b_tx_u_t, 6)
    return rows


def ook_sweep(seed: int = 42) -> List[dict]:
    """OOK BER vs SNR over a grid of (distance, coil current, turns)."""
    rng_bits = random.Random(seed)
    bits = [rng_bits.randint(0, 1) for _ in range(200)]  # fixed pseudorandom payload
    spec = MagnetometerSpec("BMM350", B_NOISE_BMM350_XY_U_T,
                            B_NOISE_BMM350_Z_U_T, 400.0)
    rows: List[dict] = []
    for d_cm in (1.0, 2.0, 3.0, 5.0, 8.0):
        for i_ma in (100.0, 200.0, 400.0):
            for n in (100, 200):
                coil = CoilParams(n_turns=n, radius_m=6.0 / 1000.0,
                                  current_a=i_ma / 1000.0)
                res = simulate_ook_transmission(bits, coil, d_cm / 100.0, spec,
                                                theta_rad=0.0,
                                                samples_per_symbol=10, seed=seed,
                                                subtract_baseline=True)
                rows.append({
                    "d_cm": d_cm, "current_ma": i_ma, "n_turns": n,
                    "snr_db": round(res.snr_db, 3), "ber": round(res.ber, 5),
                    "errors": res.errors, "n_bits": res.n_bits,
                    "seed": seed,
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
            "b_noise_bmm350_xy_u_t": B_NOISE_BMM350_XY_U_T,
            "b_noise_bmm350_z_u_t": B_NOISE_BMM350_Z_U_T,
            "b_noise_ak0991x_u_t": B_NOISE_AK0991X_U_T,
            "b_noise_ak09940a_u_t": B_NOISE_AK09940A_U_T,
            "detection_snr_threshold": DETECTION_SNR_THRESHOLD,
            "lra_f0_range_hz": LRA_F0_RANGE_HZ,
            "lra_current_range_ma": LRA_CURRENT_RANGE_MA,
        },
        "range_sweep": sweep_range_table(),
        "ook_sweep_seed_42": ook_sweep(seed=42),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
