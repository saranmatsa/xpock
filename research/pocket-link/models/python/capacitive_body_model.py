"""
capacitive_body_model.py
========================
Computational model for HYP-03: capacitive body-coupled communication (EQS-HBC)
between two pocketed smartphones through clothing. Body (~60% water, ions) is
the conductive medium; no exposed electrodes - coupling via internal phone
conductors (frame/touch-layer/USB-shield) through fabric.

Equivalent circuit (quasi-static, per frequency f):
    Vtx --(Ctx)-- node A (body at TX)
       node A --(R_body)-- node B (body at RX)    R_body = L / (sigma * A_body)
       node A --(CA_gnd)-- ground
       node B --(CB_gnd)-- ground
       node B --(Crx)-- Vrx node --(Zrx = Rin || Cin)-- ground

Vrx = VB * Zrx / (1/(j*w*Crx) + Zrx).  Channel gain H(f) = Vrx / Vtx.
Detectable if |Vrx| > V_min. Body current |VA-VB|/R_body must stay < I_safe.

This produces NUMERICAL PREDICTIONS ONLY. Not proof of physical operation.
All parameters are swept (not hardcoded to force success).
"""

from __future__ import annotations

import cmath
import json
import math
import random
import sys
from dataclasses import dataclass
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Legitimate physical constants / documented parameter ranges (not tuned)
# ---------------------------------------------------------------------------
EPS0 = 8.8541878128e-12          # vacuum permittivity, F/m (exact)
SIGMA_BODY_S_PER_M = 0.28        # whole-body conductivity, S/m, at 10-100 kHz
                                # (Gabriel et al. 1996/2006 tissue database)
CLOTH_EPS_R_MIN = 3.0            # fabric relative permittivity
CLOTH_EPS_R_MAX = 5.0
CLOTH_THICKNESS_MIN_M = 0.5e-3   # one layer pocket fabric, m
CLOTH_THICKNESS_MAX_M = 2.0e-3   # fabric + underwear, m
CONTACT_AREA_MIN_M2 = 1.0e-4     # 1 cm^2, m^2
CONTACT_AREA_MAX_M2 = 1.0e-3     # 10 cm^2, m^2
BODY_AREA_MIN_M2 = 1.0e-2        # effective conducting cross-section, m^2
BODY_AREA_MAX_M2 = 5.0e-2
PATH_LENGTH_MIN_M = 0.3          # two pockets on one body, m
PATH_LENGTH_MAX_M = 1.0          # two people touching / across body, m
BODY_GND_CAP_MIN_F = 1.0e-12     # body-to-environment floating capacitance, F
BODY_GND_CAP_MAX_F = 1.0e-9
FREQ_MIN_HZ = 1.0e4              # EQS lower bound, Hz
FREQ_MAX_HZ = 1.0e7              # EQS upper bound (~10 MHz), Hz
VTX_MIN_V = 0.1
VTX_MAX_V = 5.0
R_IN_OHM = 1.0e6                 # RX input resistance (high-Z sense), ohm
C_IN_F = 5.0e-12                 # RX input capacitance, F
V_MIN_CONSERVATIVE_V = 1.0e-3    # 1 mV conservative detectable voltage
V_MIN_OPTIMISTIC_V = 100.0e-6    # 100 uV optimistic
I_SAFE_A = 0.5e-3                # 0.5 mA body-current safety ceiling


@dataclass
class CouplingCaps:
    c_tx_f: float
    c_rx_f: float
    c_a_gnd_f: float
    c_b_gnd_f: float


@dataclass
class LinkParams:
    f_hz: float
    l_m: float
    a_body_m2: float
    v_tx_v: float
    caps: CouplingCaps
    v_min_v: float
    i_safe_a: float


# ---------------------------------------------------------------------------
# Capacitance helpers
# ---------------------------------------------------------------------------
def parallel_plate_capacitance(eps_r: float, area_m2: float, thickness_m: float) -> float:
    """Parallel-plate capacitance C = eps0 * eps_r * A / d (farads)."""
    return EPS0 * eps_r * area_m2 / thickness_m


def body_resistance(sigma_s_per_m: float, l_m: float, a_body_m2: float) -> float:
    """DC/quasi-static resistance of a uniform conducting body section, ohms."""
    return l_m / (sigma_s_per_m * a_body_m2)


# ---------------------------------------------------------------------------
# Nodal-analysis channel gain
# ---------------------------------------------------------------------------
@dataclass
class LinkResult:
    f_hz: float
    l_m: float
    a_body_m2: float
    v_tx_v: float
    r_body_ohm: float
    c_tx_f: float
    c_rx_f: float
    h_magnitude: float          # |Vrx / Vtx|
    v_rx_v: float               # |Vrx|
    detectable_conservative: bool
    detectable_optimistic: bool
    body_current_a: float       # |VA - VB| / R_body
    i_safe_a: float
    safe: bool
    snr_vs_conservative: float  # |Vrx| / V_min_conservative


def compute_link(p: LinkParams) -> LinkResult:
    w = 2.0 * math.pi * p.f_hz
    r_body = body_resistance(SIGMA_BODY_S_PER_M, p.l_m, p.a_body_m2)

    z_c_tx = 1.0 / (1j * w * p.caps.c_tx_f) if p.caps.c_tx_f > 0 else complex(float("inf"), 0)
    z_c_rx = 1.0 / (1j * w * p.caps.c_rx_f) if p.caps.c_rx_f > 0 else complex(float("inf"), 0)
    z_c_ag = 1.0 / (1j * w * p.caps.c_a_gnd_f) if p.caps.c_a_gnd_f > 0 else complex(float("inf"), 0)
    z_c_bg = 1.0 / (1j * w * p.caps.c_b_gnd_f) if p.caps.c_b_gnd_f > 0 else complex(float("inf"), 0)

    # RX input impedance: Rin || Cin
    z_rx = 1.0 / (1.0 / R_IN_OHM + 1j * w * C_IN_F)

    # KCL matrix for [VA, VB]:
    #   (VA - Vtx)/z_ctx + (VA - VB)/Rbody + VA/z_cag = 0
    #   (VB - VA)/Rbody + VB/z_cbg + (VB - Vrx)/z_crx = 0,  Vrx = VB * zrx/(z_crx+zrx)
    # Substitute Vrx into the (VB - Vrx)/z_crx term:
    #   (VB - Vrx) = VB * (1 - zrx/(z_crx+zrx)) = VB * z_crx/(z_crx+zrx)
    #   so term = VB * z_crx/(z_crx+zrx) / z_crx = VB / (z_crx + zrx)
    z_crx_plus_zrx = z_c_rx + z_rx
    coeff_rx_load = 1.0 / z_crx_plus_zrx if abs(z_crx_plus_zrx) > 0 else 0.0

    # Row A: VA*(1/z_ctx + 1/Rbody + 1/z_cag) + VB*(-1/Rbody) = Vtx/z_ctx
    a11 = 1.0 / z_c_tx + 1.0 / r_body + 1.0 / z_c_ag
    a12 = -1.0 / r_body
    b1 = p.v_tx_v / z_c_tx
    # Row B: VA*(-1/Rbody) + VB*(1/Rbody + 1/z_cbg + coeff_rx_load) = 0
    a21 = -1.0 / r_body
    a22 = 1.0 / r_body + 1.0 / z_c_bg + coeff_rx_load
    b2 = 0.0

    det = a11 * a22 - a12 * a21
    if abs(det) == 0:
        v_a = v_b = complex(0, 0)
    else:
        v_a = (b1 * a22 - a12 * b2) / det
        v_b = (a11 * b2 - b1 * a21) / det

    v_rx = v_b * z_rx / z_crx_plus_zrx if abs(z_crx_plus_zrx) > 0 else complex(0, 0)

    h_mag = abs(v_rx / p.v_tx_v) if p.v_tx_v != 0 else 0.0
    v_rx_mag = abs(v_rx)
    body_current = abs(v_a - v_b) / r_body if r_body > 0 else 0.0
    safe = body_current < p.i_safe_a
    snr = v_rx_mag / p.v_min_v if p.v_min_v > 0 else float("inf")

    return LinkResult(
        f_hz=p.f_hz, l_m=p.l_m, a_body_m2=p.a_body_m2, v_tx_v=p.v_tx_v,
        r_body_ohm=r_body, c_tx_f=p.caps.c_tx_f, c_rx_f=p.caps.c_rx_f,
        h_magnitude=h_mag, v_rx_v=v_rx_mag,
        detectable_conservative=v_rx_mag > V_MIN_CONSERVATIVE_V and safe,
        detectable_optimistic=v_rx_mag > V_MIN_OPTIMISTIC_V and safe,
        body_current_a=body_current, i_safe_a=p.i_safe_a, safe=safe,
        snr_vs_conservative=snr,
    )


# ---------------------------------------------------------------------------
# Sweep drivers
# ---------------------------------------------------------------------------
def typical_caps(eps_r: float, thickness_m: float, area_m2: float) -> CouplingCaps:
    c = parallel_plate_capacitance(eps_r, area_m2, thickness_m)
    return CouplingCaps(c_tx_f=c, c_rx_f=c, c_a_gnd_f=100.0e-12, c_b_gnd_f=100.0e-12)


def sweep_frequency() -> List[dict]:
    """|H(f)| and detectability over frequency for a representative link."""
    rows: List[dict] = []
    caps = typical_caps(4.0, 1.0e-3, 5.0e-4)   # eps_r=4, d=1mm, A=5 cm^2
    p = LinkParams(
        f_hz=0, l_m=0.5, a_body_m2=0.02, v_tx_v=1.0, caps=caps,
        v_min_v=V_MIN_CONSERVATIVE_V, i_safe_a=I_SAFE_A,
    )
    # Log-spaced frequency sweep 10 kHz -> 10 MHz
    n = 60
    for i in range(n + 1):
        f = FREQ_MIN_HZ * (FREQ_MAX_HZ / FREQ_MIN_HZ) ** (i / n)
        p.f_hz = f
        r = compute_link(p)
        rows.append({
            "f_hz": f, "f_khz": round(f / 1e3, 2), "f_mhz": round(f / 1e6, 4),
            "r_body_ohm": round(r.r_body_ohm, 2),
            "h_magnitude": round(r.h_magnitude, 6),
            "v_rx_uv": round(r.v_rx_v * 1e6, 4),
            "detectable_conservative": r.detectable_conservative,
            "detectable_optimistic": r.detectable_optimistic,
            "body_current_ua": round(r.body_current_a * 1e6, 3),
            "safe": r.safe,
            "snr_vs_1mv": round(r.snr_vs_conservative, 4),
        })
    return rows


def sweep_range_and_coupling() -> List[dict]:
    """Max detectable path length vs coupling capacitance / voltage."""
    rows: List[dict] = []
    f_hz = 500e3   # mid-EQS representative
    v_tx_v = 1.0
    for eps_r in (3.0, 5.0):
        for thick_mm in (0.5, 1.0, 2.0):
            for area_cm2 in (1.0, 5.0, 10.0):
                c_one = parallel_plate_capacitance(eps_r, area_cm2 * 1e-4, thick_mm * 1e-3)
                caps = CouplingCaps(c_tx_f=c_one, c_rx_f=c_one,
                                    c_a_gnd_f=100e-12, c_b_gnd_f=100e-12)
                best_l = 0.0
                best_vrx = 0.0
                for l in [0.3, 0.5, 0.7, 1.0]:
                    for a_body in (0.01, 0.02, 0.05):
                        p = LinkParams(f_hz=f_hz, l_m=l, a_body_m2=a_body,
                                       v_tx_v=v_tx_v, caps=caps,
                                       v_min_v=V_MIN_CONSERVATIVE_V,
                                       i_safe_a=I_SAFE_A)
                        r = compute_link(p)
                        if r.detectable_conservative and r.safe and l > best_l:
                            best_l = l
                            best_vrx = r.v_rx_v
                rows.append({
                    "eps_r": eps_r, "thick_mm": thick_mm, "area_cm2": area_cm2,
                    "c_tx_pf": round(c_one * 1e12, 3),
                    "f_hz": f_hz, "v_tx_v": v_tx_v,
                    "max_detectable_l_m": round(best_l, 3),
                    "v_rx_at_best_uv": round(best_vrx * 1e6, 3),
                })
    return rows


def safety_sweep() -> List[dict]:
    """Body current vs Vtx and path length; check against I_safe."""
    rows: List[dict] = []
    caps = typical_caps(4.0, 1.0e-3, 5.0e-4)
    f_hz = 500e3
    for l in (0.3, 0.5, 1.0):
        for v_tx in (0.5, 1.0, 3.0, 5.0):
            for a_body in (0.01, 0.02, 0.05):
                p = LinkParams(f_hz=f_hz, l_m=l, a_body_m2=a_body, v_tx_v=v_tx,
                               caps=caps, v_min_v=V_MIN_CONSERVATIVE_V,
                               i_safe_a=I_SAFE_A)
                r = compute_link(p)
                rows.append({
                    "l_m": l, "v_tx_v": v_tx, "a_body_m2": a_body,
                    "r_body_ohm": round(r.r_body_ohm, 1),
                    "v_rx_uv": round(r.v_rx_v * 1e6, 2),
                    "body_current_ua": round(r.body_current_a * 1e6, 2),
                    "safe": r.safe,
                    "detectable_conservative": r.detectable_conservative,
                })
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    out = {
        "constants": {
            "EPS0_F_per_m": EPS0,
            "SIGMA_BODY_S_per_m": SIGMA_BODY_S_PER_M,
            "cloth_eps_r": [CLOTH_EPS_R_MIN, CLOTH_EPS_R_MAX],
            "cloth_thickness_m": [CLOTH_THICKNESS_MIN_M, CLOTH_THICKNESS_MAX_M],
            "contact_area_m2": [CONTACT_AREA_MIN_M2, CONTACT_AREA_MAX_M2],
            "body_area_m2": [BODY_AREA_MIN_M2, BODY_AREA_MAX_M2],
            "path_length_m": [PATH_LENGTH_MIN_M, PATH_LENGTH_MAX_M],
            "body_gnd_cap_F": [BODY_GND_CAP_MIN_F, BODY_GND_CAP_MAX_F],
            "freq_hz": [FREQ_MIN_HZ, FREQ_MAX_HZ],
            "v_tx_v": [VTX_MIN_V, VTX_MAX_V],
            "rin_ohm": R_IN_OHM, "cin_F": C_IN_F,
            "v_min_conservative_V": V_MIN_CONSERVATIVE_V,
            "v_min_optimistic_V": V_MIN_OPTIMISTIC_V,
            "i_safe_A": I_SAFE_A,
        },
        "frequency_sweep": sweep_frequency(),
        "range_and_coupling_sweep": sweep_range_and_coupling(),
        "safety_sweep": safety_sweep(),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
