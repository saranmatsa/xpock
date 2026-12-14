"""
tornado_hyp03.py
================
Worst-case / one-at-a-time (tornado) sensitivity analysis for HYP-03
capacitive body-coupled communication.

Purpose: determine which parameters most reduce |Vrx| (worst case) and
whether ANY plausible combination still clears the conservative detection
threshold (1 mV) while staying under the body-current safety limit (0.5 mA).

Method: baseline parameter set; then vary each parameter independently
across its documented range while holding all others at baseline. Report
|Vrx|, body current, detectability, and safety for each extreme. This is
a NUMERICAL SENSITIVITY STUDY, not a hardware measurement.

Reuses the nodal-analysis solver from capacitive_body_model.py.
"""

from __future__ import annotations

import json
import math
import sys

sys.path.insert(0, ".")
from capacitive_body_model import (
    CouplingCaps, LinkParams, compute_link,
    SIGMA_BODY_S_PER_M, EPS0,
    V_MIN_CONSERVATIVE_V, I_SAFE_A,
)


def make_caps(eps_r: float, thickness_m: float, area_m2: float) -> CouplingCaps:
    c = EPS0 * eps_r * area_m2 / thickness_m
    return CouplingCaps(c_tx_f=c, c_rx_f=c, c_a_gnd_f=100e-12, c_b_gnd_f=100e-12)


# ---------------------------------------------------------------------------
# Baseline (nominal, mid-range) link
# ---------------------------------------------------------------------------
BASELINE = dict(
    f_hz=500e3,
    l_m=0.5,
    a_body_m2=0.02,
    v_tx_v=1.0,
    eps_r=4.0,
    cloth_thickness_m=1.0e-3,
    contact_area_m2=5.0e-4,
    c_a_gnd_f=100e-12,
    c_b_gnd_f=100e-12,
    rin_ohm=1.0e6,
    cin_f=5e-12,
)


def link_from(p: dict) -> LinkParams:
    caps = make_caps(p["eps_r"], p["cloth_thickness_m"], p["contact_area_m2"])
    caps.c_a_gnd_f = p["c_a_gnd_f"]
    caps.c_b_gnd_f = p["c_b_gnd_f"]
    return LinkParams(
        f_hz=p["f_hz"], l_m=p["l_m"], a_body_m2=p["a_body_m2"],
        v_tx_v=p["v_tx_v"], caps=caps,
        v_min_v=V_MIN_CONSERVATIVE_V, i_safe_a=I_SAFE_A,
    )


def summarize(tag: str, p: dict) -> dict:
    r = compute_link(link_from(p))
    return {
        "tag": tag,
        "f_hz": p["f_hz"], "l_m": p["l_m"], "a_body_m2": p["a_body_m2"],
        "v_tx_v": p["v_tx_v"], "eps_r": p["eps_r"],
        "cloth_thickness_mm": p["cloth_thickness_m"] * 1e3,
        "contact_area_cm2": p["contact_area_m2"] * 1e4,
        "c_a_gnd_pF": p["c_a_gnd_f"] * 1e12,
        "c_b_gnd_pF": p["c_b_gnd_f"] * 1e12,
        "v_rx_uv": round(r.v_rx_v * 1e6, 3),
        "h_magnitude": round(r.h_magnitude, 6),
        "body_current_ua": round(r.body_current_a * 1e6, 3),
        "safe": r.safe,
        "detectable_conservative": r.detectable_conservative,
        "snr_vs_1mv": round(r.snr_vs_conservative, 4),
    }


def main() -> int:
    base = summarize("BASELINE", BASELINE)
    print("BASELINE:", json.dumps(base, indent=2))

    # One-at-a-time extremes around baseline
    runs: list[dict] = []

    def variant(tag: str, **overrides):
        p = dict(BASELINE)
        p.update(overrides)
        runs.append(summarize(tag, p))

    # Frequency extremes
    variant("f_LO_10kHz", f_hz=10e3)
    variant("f_HI_10MHz", f_hz=10e6)

    # Path length extremes
    variant("L_SHORT_0.3m", l_m=0.3)
    variant("L_LONG_1.0m", l_m=1.0)

    # Body cross-section extremes (contact quality)
    variant("A_SMALL_0.01m2_dry", a_body_m2=0.01)
    variant("A_LARGE_0.05m2_wet", a_body_m2=0.05)

    # Transmit voltage extremes
    variant("Vtx_LO_0.1V", v_tx_v=0.1)
    variant("Vtx_HI_5V", v_tx_v=5.0)

    # Cloth permittivity extremes
    variant("epsR_LO_3", eps_r=3.0)
    variant("epsR_HI_5", eps_r=5.0)

    # Cloth thickness extremes (1 vs 2 layers)
    variant("cloth_THIN_0.5mm", cloth_thickness_m=0.5e-3)
    variant("cloth_THICK_2mm", cloth_thickness_m=2.0e-3)

    # Contact area extremes
    variant("area_SMALL_1cm2", contact_area_m2=1.0e-4)
    variant("area_LARGE_10cm2", contact_area_m2=1.0e-3)

    # Body-to-environment ground capacitance extremes
    variant("cGnd_LO_1pF", c_a_gnd_f=1e-12, c_b_gnd_f=1e-12)
    variant("cGnd_HI_1nF", c_a_gnd_f=1e-9, c_b_gnd_f=1e-9)

    # ---- WORST-CASE COMBINATION (all adverse simultaneously) ----
    worst = dict(BASELINE)
    worst.update(
        f_hz=10e3,          # low f -> high capacitive reactance
        l_m=1.0,            # longest path -> highest R_body
        a_body_m2=0.01,     # small cross-section (dry/poor contact)
        v_tx_v=0.1,         # low drive (safety/conservative)
        eps_r=3.0,          # low permittivity fabric
        cloth_thickness_m=2.0e-3,  # thick clothing
        contact_area_m2=1.0e-4,    # tiny contact area
        c_a_gnd_f=1e-9,     # high body-to-environment leakage
        c_b_gnd_f=1e-9,
    )
    runs.append(summarize("WORST_COMBINATION", worst))

    # ---- BEST-CASE COMBINATION (reference) ----
    best = dict(BASELINE)
    best.update(
        f_hz=1e6,
        l_m=0.3,
        a_body_m2=0.05,
        v_tx_v=5.0,
        eps_r=5.0,
        cloth_thickness_m=0.5e-3,
        contact_area_m2=1.0e-3,
        c_a_gnd_f=1e-12,
        c_b_gnd_f=1e-12,
    )
    runs.append(summarize("BEST_COMBINATION", best))

    print("\nONE-AT-A-TIME EXTREMES (sorted by v_rx_uv ascending):")
    runs_sorted = sorted(runs, key=lambda d: d["v_rx_uv"])
    for d in runs_sorted:
        print(
            f"{d['tag']:28s} Vrx={d['v_rx_uv']:>10} uV  "
            f"I_body={d['body_current_ua']:>8} uA  "
            f"safe={str(d['safe']):5} det1mV={str(d['detectable_conservative']):5}  SNR={d['snr_vs_1mv']:>7}"
        )

    out = {"baseline": base, "runs": runs_sorted}
    with open("tornado_hyp03_run.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print("\nSaved tornado_hyp03_run.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
