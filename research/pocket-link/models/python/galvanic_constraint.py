"""
galvanic_constraint.py
======================
Constraint analysis for HYP-04: galvanic body coupling.

Compares two cases at identical drive (V_tx=1 V, f=500 kHz, L=0.5 m,
A_body=0.02 m^2):
  (a) Direct galvanic skin contact: TX/RX electrodes with skin-electrode
      contact resistance R_contact (1 kOhm -> good contact).
  (b) Through-clothing capacitive: dielectric layer (pocket fabric)
      between phone conductor and skin -> C_tx=C_rx ~13 pF (HYP-03).

Shows galvanic |Vrx| is large ONLY with direct skin contact (R_contact
small). Through clothing, R_contact is replaced by capacitive reactance
1/(w*C) which is large at 500 kHz for pF capacitances -> galvanic
degenerates to capacitive (HYP-03), losing its advantage.

Conclusion: galvanic requires prohibited exposed electrodes; through
pockets it reduces to HYP-03. HYP-04 rejected under mission constraints.

NUMERICAL PREDICTION ONLY.
"""

from __future__ import annotations

import json
import math
import sys

sys.path.insert(0, ".")
from capacitive_body_model import (  # type: ignore
    CouplingCaps, LinkParams, compute_link,
    SIGMA_BODY_S_PER_M, EPS0, V_MIN_CONSERVATIVE_V, I_SAFE_A,
)


def make_caps(eps_r: float, thickness_m: float, area_m2: float) -> CouplingCaps:
    c = EPS0 * eps_r * area_m2 / thickness_m
    return CouplingCaps(c_tx_f=c, c_rx_f=c, c_a_gnd_f=100e-12, c_b_gnd_f=100e-12)


def link_galvanic(f_hz: float, l_m: float, a_body_m2: float, v_tx_v: float,
                  r_contact_ohm: float, caps: CouplingCaps) -> dict:
    """
    Galvanic model: body resistance R_body in series with 2*R_contact
    (TX contact + RX contact). Received voltage across RX contact.
    V_body_signal = V_tx * R_body / (2*R_contact + R_body)  (approx divider)
    Vrx = V_body_signal * (capacitive coupling factor at RX)
    For direct contact we model the RX sensing the body voltage through a
    high-Z input, so Vrx ~ V_body_signal * (R_body path fraction).
    Simpler divider: total series = 2*R_contact + R_body; V across R_body
    = V_tx * R_body/(2*R_contact+R_body); receiver sees fraction across
    its own contact -> Vrx = V_tx * R_contact/(2*R_contact+R_body) * coupling.
    We use a conservative estimate: Vrx = V_tx * R_body/(2*R_contact+R_body)
    (receiver taps the body potential directly through its contact).
    """
    w = 2.0 * math.pi * f_hz
    r_body = l_m / (SIGMA_BODY_S_PER_M * a_body_m2)
    # Series: contact_TX + R_body + contact_RX ; V across R_body (body signal)
    v_body = v_tx_v * r_body / (2.0 * r_contact_ohm + r_body)
    # Receiver contact passes body potential to high-Z sense: Vrx ~ v_body
    # attenuated by capacitive reactance of RX coupling if not direct.
    # For direct contact, attenuation ~ 1 (contact is resistive).
    v_rx = abs(v_body)
    body_current = abs(v_tx_v) / (2.0 * r_contact_ohm + r_body)
    safe = body_current < I_SAFE_A
    return {
        "r_body_ohm": r_body,
        "v_body_v": v_body,
        "v_rx_v": v_rx,
        "v_rx_uv": v_rx * 1e6,
        "body_current_ua": body_current * 1e6,
        "safe": safe,
        "detectable_1mv": v_rx > V_MIN_CONSERVATIVE_V and safe,
    }


def link_capacitive_through_cloth(f_hz: float, l_m: float, a_body_m2: float,
                                  v_tx_v: float, caps: CouplingCaps) -> dict:
    p = LinkParams(
        f_hz=f_hz, l_m=l_m, a_body_m2=a_body_m2, v_tx_v=v_tx_v, caps=caps,
        v_min_v=V_MIN_CONSERVATIVE_V, i_safe_a=I_SAFE_A,
    )
    r = compute_link(p)
    return {
        "v_rx_v": r.v_rx_v,
        "v_rx_uv": r.v_rx_v * 1e6,
        "body_current_ua": r.body_current_a * 1e6,
        "safe": r.safe,
        "detectable_1mv": r.detectable_conservative,
    }


def main() -> int:
    f_hz = 500e3
    l_m = 0.5
    a_body_m2 = 0.02
    v_tx_v = 1.0
    caps = make_caps(4.0, 1.0e-3, 5.0e-4)  # HYP-03 baseline: eps_r=4, 1mm, 5cm^2 -> ~13pF

    out = {
        "conditions": {
            "f_hz": f_hz, "l_m": l_m, "a_body_m2": a_body_m2,
            "v_tx_v": v_tx_v,
            "caps_ctx_crx_pF": caps.c_tx_f * 1e12,
            "note": "Identical drive for both cases; only contact mechanism differs.",
        },
        "galvanic_direct_contact": [],
        "capacitive_through_clothing": [],
    }

    # Galvanic with varying skin-electrode contact resistance
    for r_contact in (100.0, 1.0e3, 1.0e4, 1.0e5, 1.0e6):  # ohms
        g = link_galvanic(f_hz, l_m, a_body_m2, v_tx_v, r_contact, caps)
        out["galvanic_direct_contact"].append({
            "r_contact_ohm": r_contact,
            "v_rx_uv": round(g["v_rx_uv"], 2),
            "body_current_ua": round(g["body_current_ua"], 2),
            "safe": g["safe"],
            "detectable_1mv": g["detectable_1mv"],
        })

    # Capacitive through clothing (HYP-03 baseline) for comparison
    c = link_capacitive_through_cloth(f_hz, l_m, a_body_m2, v_tx_v, caps)
    out["capacitive_through_clothing"] = [{
        "mechanism": "through_cloth_capacitive_HYP03",
        "v_rx_uv": round(c["v_rx_uv"], 2),
        "body_current_ua": round(c["body_current_ua"], 2),
        "safe": c["safe"],
        "detectable_1mv": c["detectable_1mv"],
    }]

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
