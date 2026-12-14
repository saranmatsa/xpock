"""
am_magnetic_model.py
====================
Computational model for HYP-02: amplitude-modulated magnetic induction (AM/ASK)
via an LRA voice coil at/near mechanical resonance, received by a 3-axis
magnetometer with envelope detection.

Transmitted current (envelope form):
    I(t) = I0 * (1 + m * s(t)) * cos(2*pi*f_c*t),  s(t) in {-1,+1} NRZ
Received field magnitude |B(t)| = k * I(t)-envelope + Earth DC offset + noise.
Receiver: rectify |B(t)|, moving-average over ~1/f_c to get envelope E(t),
slice E(t) vs threshold -> bits.

Critical constraint tested: magnetometer ODR must be high enough to resolve
the carrier f_c for envelope detection (ODR >> f_c). If ODR < 2*f_c the
carrier aliases and envelope detection fails - this is the core falsifier.

NUMERICAL PREDICTION ONLY. Not proof of physical operation.
"""

from __future__ import annotations

import json
import math
import random
import sys
from dataclasses import dataclass
from typing import List, Tuple

# Reuse magnetic field computation from HYP-01 model
sys.path.insert(0, ".")
from magnetic_channel_model import (  # type: ignore
    CoilParams, field_dipole, DETECTION_SNR_THRESHOLD,
    B_NOISE_BMM350_XY_U_T, B_NOISE_AK0991X_U_T, B_NOISE_AK09940A_U_T,
    EARTH_FIELD_U_T,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LRA_F0_MIN_HZ = 135.0
LRA_F0_MAX_HZ = 235.0


@dataclass
class MagSpec:
    name: str
    noise_xy_u_t: float
    odr_hz: float


MAG_SPECS = {
    "AK0991x": MagSpec("AK0991x", B_NOISE_AK0991X_U_T, 100.0),   # ~100 Hz ODR
    "BMM350":  MagSpec("BMM350",  B_NOISE_BMM350_XY_U_T, 400.0),  # 400 Hz ODR
    "AK09940A":MagSpec("AK09940A",B_NOISE_AK09940A_U_T, 2500.0),  # 2.5 kHz ODR
}


# ---------------------------------------------------------------------------
# Signal generation
# ---------------------------------------------------------------------------
def generate_am_waveform(bits: List[int], f_c_hz: float, odr_hz: float,
                         m: float, samples_per_bit: int,
                         seed: int = 0) -> Tuple[List[float], List[float]]:
    """Generate sampled AM carrier + message envelope.
    Returns (t, envelope_true) where envelope_true = 1 + m*s(t).
    Carrier: cos(2*pi*f_c*t); message s(t)=+1 for bit 1, -1 for bit 0 (NRZ).
    """
    rng = random.Random(seed)
    dt = 1.0 / odr_hz
    t: List[float] = []
    env: List[float] = []
    n_bits = len(bits)
    for bi, bit in enumerate(bits):
        s = 1.0 if bit == 1 else -1.0
        for si in range(samples_per_bit):
            ti = (bi * samples_per_bit + si) * dt
            t.append(ti)
            env.append(1.0 + m * s)
    return t, env


def received_field_samples(t: List[float], env: List[float], b_tx_u_t: float,
                           f_c_hz: float, spec: MagSpec,
                           earth_field_u_t: float = EARTH_FIELD_U_T,
                           seed: int = 0) -> List[float]:
    """Received 3-axis magnitude samples: Earth DC + field*envelope + noise.
    The magnetometer samples |B| at ODR. We model the magnitude as
        B_meas = | earth_vector + B_tx_vec(t) |
    Approximated as earth_field_u_t + b_tx_u_t*env*|cos(2*pi f_c t)| for the
    aligned axis, plus per-axis Gaussian noise combined in magnitude.
    """
    rng = random.Random(seed + 1)
    dt = 1.0 / spec.odr_hz
    noise = spec.noise_xy_u_t
    samples: List[float] = []
    for ti, e in zip(t, env):
        carrier = abs(math.cos(2.0 * math.pi * f_c_hz * ti))
        sig = earth_field_u_t + b_tx_u_t * max(e, 0.0) * carrier
        # 3-axis noise combined (rms of 3 axes)
        n = math.sqrt(sum(rng.gauss(0.0, noise) ** 2 for _ in range(3)))
        samples.append(sig + n)
    return samples


def envelope_detect(samples: List[float], f_c_hz: float, odr_hz: float) -> List[float]:
    """Moving-average envelope over approx one carrier period (rounded to samples)."""
    n_avg = max(1, int(round(odr_hz / f_c_hz)))
    env: List[float] = []
    for i in range(len(samples)):
        lo = max(0, i - n_avg // 2)
        hi = min(len(samples), i + n_avg // 2 + 1)
        window = samples[lo:hi]
        env.append(sum(window) / len(window))
    return env


def demodulate_ask(env: List[float], samples_per_bit: int,
                   threshold_offset: float = 0.5) -> List[int]:
    """Slice envelope per bit: mean envelope over bit window vs mid-threshold."""
    n_bits = len(env) // samples_per_bit
    bits: List[int] = []
    # Estimate '0' and '1' envelope levels from the extremes for threshold.
    all_env = sorted(env)
    e_min = all_env[max(1, len(all_env) // 20)]
    e_max = all_env[min(len(all_env) - 1, len(all_env) * 19 // 20)]
    thr = e_min + threshold_offset * (e_max - e_min)
    for bi in range(n_bits):
        window = env[bi * samples_per_bit:(bi + 1) * samples_per_bit]
        e_mean = sum(window) / len(window)
        bits.append(1 if e_mean > thr else 0)
    return bits


@dataclass
class AmResult:
    seed: int
    f_c_hz: float
    odr_hz: float
    m: float
    d_cm: float
    i_ma: float
    n_turns: int
    snr_db: float
    samples_per_carrier: float
    carrier_resolvable: bool   # ODR >= 4*f_c for reasonable envelope
    ber: float
    errors: int
    n_bits: int
    note: str


def simulate_am_transmission(bits: List[int], coil: CoilParams, d_m: float,
                             spec: MagSpec, f_c_hz: float, m: float,
                             seed: int = 0,
                             earth_field_u_t: float = EARTH_FIELD_U_T) -> AmResult:
    """End-to-end AM simulation with envelope detection."""
    # Oversample internally for carrier resolution, then downsample to ODR.
    oversample = 16  # internal samples per ODR interval to simulate carrier
    internal_odr = spec.odr_hz * oversample

    # Field at receiver (aligned, axial) from dipole model
    b_tx_u_t = abs(field_dipole(coil, d_m, 0.0)) * 1e6
    snr = b_tx_u_t / spec.noise_xy_u_t if spec.noise_xy_u_t > 0 else float("inf")
    snr_db = 10.0 * math.log10(snr) if snr > 0 else float("-inf")

    # Determine samples per bit at ODR
    # Choose bit duration so we get >= 4 samples/bit at ODR (minimal)
    samples_per_bit = max(4, int(round(spec.odr_hz / 50)))  # target ~50 bps max symbol rate
    if samples_per_bit < 4:
        samples_per_bit = 4

    # Generate at internal resolution, then the envelope detector works on ODR samples.
    # Simpler: generate directly at ODR but require carrier resolvable.
    samples_per_carrier = spec.odr_hz / f_c_hz
    carrier_resolvable = spec.odr_hz >= 4.0 * f_c_hz

    t, env_true = generate_am_waveform(bits, f_c_hz, spec.odr_hz, m,
                                       samples_per_bit, seed=seed)
    # Note: generate_am_waveform produces one sample per (bit*samples_per_bit) at ODR,
    # but the carrier cos() is evaluated at those ODR times -> aliases if ODR too low.
    # This is INTENTIONAL: it models aliasing when ODR < 2*f_c.

    samples = received_field_samples(t, env_true, b_tx_u_t, f_c_hz, spec,
                                     earth_field_u_t=earth_field_u_t, seed=seed)
    env_est = envelope_detect(samples, f_c_hz, spec.odr_hz)
    dec_bits = demodulate_ask(env_est, samples_per_bit)

    errors = sum(1 for b, d in zip(bits, dec_bits) if b != d)
    ber = errors / len(bits) if bits else 0.0

    return AmResult(
        seed=seed, f_c_hz=f_c_hz, odr_hz=spec.odr_hz, m=m, d_cm=d_m * 100,
        i_ma=coil.current_a * 1000, n_turns=coil.n_turns,
        snr_db=snr_db, samples_per_carrier=samples_per_carrier,
        carrier_resolvable=carrier_resolvable, ber=ber, errors=errors,
        n_bits=len(bits),
        note=("resolvable" if carrier_resolvable else "CARRIER_ALIASED_ODR_too_low"),
    )


def sweep(seed: int = 7) -> List[dict]:
    """AM sweep over f_c, ODR, m, d, coil."""
    bits = [random.Random(seed).randint(0, 1) for _ in range(400)]
    rows: List[dict] = []
    f_cs = (135.0, 180.0, 235.0)
    ms = (0.3, 0.6, 1.0)
    d_cms = (1.0, 3.0, 5.0, 8.0)
    for spec_name, spec in MAG_SPECS.items():
        for f_c in f_cs:
            carrier_resolvable = spec.odr_hz >= 4.0 * f_c
            for m in ms:
                for d_cm in d_cms:
                    coil = CoilParams(n_turns=100, radius_m=6.0 / 1000.0,
                                      current_a=200.0 / 1000.0)
                    r = simulate_am_transmission(bits, coil, d_cm / 100.0,
                                                 spec, f_c, m, seed=seed)
                    rows.append({
                        "magnetometer": spec_name,
                        "odr_hz": spec.odr_hz,
                        "noise_u_t": spec.noise_xy_u_t,
                        "f_c_hz": f_c,
                        "m": m,
                        "d_cm": d_cm,
                        "samples_per_carrier": round(r.samples_per_carrier, 2),
                        "carrier_resolvable": r.carrier_resolvable,
                        "snr_db": round(r.snr_db, 3),
                        "ber": round(r.ber, 5),
                        "errors": r.errors,
                        "n_bits": r.n_bits,
                        "seed": seed,
                    })
    return rows


def main() -> int:
    out = {
        "constants": {
            "lra_f0_hz": [LRA_F0_MIN_HZ, LRA_F0_MAX_HZ],
            "earth_field_u_t": EARTH_FIELD_U_T,
            "b_noise_ak0991x_u_t": B_NOISE_AK0991X_U_T,
            "b_noise_bmm350_xy_u_t": B_NOISE_BMM350_XY_U_T,
            "b_noise_ak09940a_u_t": B_NOISE_AK09940A_U_T,
            "carrier_resolvable_rule": "ODR >= 4*f_c",
        },
        "sweep_seed_7": sweep(seed=7),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
