"""
achievable_envelope.py
======================
Honest achievable-envelope analysis for HX-241 targets:
  direct range >= 1,000 km/hop, throughput ~500 Mbps, latency < 20 ms,
  multi-hop store-and-forward.

Computes the ACTUAL achievable envelope given smartphone hardware limits
(0.2 W tx, 0 dBi antenna, pocket form factor) and physical laws (Friis,
Shannon, kTB, speed of light, sound). Reports the GAP to targets — never
hiding trade-offs or inventing performance figures.

Models:
  A. Max range for 500 Mbps (solve distance where Shannon capacity = 500e6)
  B. Max throughput at 1,000 km
  C. Required tx power / bandwidth for 500 Mbps at 1,000 km
  D. Multi-hop: latency & throughput vs number of 1,000 km hops
  E. Per-hop reliability / packet-loss model vs SNR

All output is a NUMERICAL PREDICTION — not a hardware measurement.

Imports core link-budget functions from link_budget_1000km.py.
"""

from __future__ import annotations

import json
import math
import sys

sys.path.insert(0, ".")
from link_budget_1000km import (  # type: ignore
    LinkParams, evaluate_link, required_tx_power_for_capacity,
    C_MPS, fspl_db, wavelength,
)


# ---------------------------------------------------------------------------
# A. Max range for 500 Mbps: bisection on distance
# ---------------------------------------------------------------------------
def max_range_for_capacity(f_hz: float, bw_hz: float, tx_power_w: float,
                           target_bps: float = 500e6,
                           d_lo_m: float = 1.0, d_hi_m: float = 2_000_000.0,
                           iters: int = 60) -> dict:
    """
    Bisection: find max distance where capacity >= target_bps.
    Returns the distance (m) and capacity at that distance, or None if even
    at d_lo the target is not met.
    """
    tx_gain_dbi = 0.0
    rx_gain_dbi = 0.0
    rx_sens_dbm = -100.0
    antenna_size_m = 0.1

    def cap_at(d_m: float) -> float:
        p = LinkParams(distance_m=d_m, frequency_hz=f_hz, tx_power_w=tx_power_w,
                       tx_gain_dbi=tx_gain_dbi, rx_gain_dbi=rx_gain_dbi,
                       rx_sensitivity_dbm=rx_sens_dbm, bandwidth_hz=bw_hz,
                       antenna_size_m=antenna_size_m)
        return evaluate_link(p).shannon_capacity_bps

    cap_lo = cap_at(d_lo_m)
    if cap_lo < target_bps:
        return {"max_range_m": None, "max_range_km": None,
                "capacity_at_lo_bps": cap_lo, "note": "target not met even at 1 m"}

    lo, hi = d_lo_m, d_hi_m
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        if cap_at(mid) >= target_bps:
            lo = mid
        else:
            hi = mid
    max_range_m = lo
    return {
        "max_range_m": max_range_m,
        "max_range_km": max_range_m / 1000.0,
        "capacity_at_max_bps": cap_at(max_range_m),
        "target_bps": target_bps,
        "frequency_hz": f_hz,
        "bandwidth_hz": bw_hz,
        "tx_power_w": tx_power_w,
    }


# ---------------------------------------------------------------------------
# B. Max throughput at 1,000 km (already have from sweep; recompute cleanly)
# ---------------------------------------------------------------------------
def throughput_at_1000km(f_hz: float, bw_hz: float, tx_power_w: float) -> dict:
    p = LinkParams(distance_m=1_000_000.0, frequency_hz=f_hz, tx_power_w=tx_power_w,
                   tx_gain_dbi=0.0, rx_gain_dbi=0.0,
                   rx_sensitivity_dbm=-100.0, bandwidth_hz=bw_hz,
                   antenna_size_m=0.1)
    r = evaluate_link(p)
    return {
        "frequency_hz": f_hz, "bandwidth_hz": bw_hz, "tx_power_w": tx_power_w,
        "fspl_db": r.fspl_db, "rx_power_dbm": r.rx_power_dbm,
        "snr_db": r.snr_db, "capacity_bps": r.shannon_capacity_bps,
        "capacity_mbps": r.shannon_capacity_bps / 1e6,
        "utilization_vs_500m": r.shannon_capacity_bps / 500e6,
        "prop_delay_ms": r.propagation_delay_ms,
    }


# ---------------------------------------------------------------------------
# C. Required tx power & bandwidth for 500 Mbps at 1,000 km
# ---------------------------------------------------------------------------
def requirements_for_500m_at_1000km(f_hz: float, bw_hz: float) -> dict:
    p = LinkParams(distance_m=1_000_000.0, frequency_hz=f_hz, tx_power_w=1.0,
                   tx_gain_dbi=0.0, rx_gain_dbi=0.0,
                   rx_sensitivity_dbm=-100.0, bandwidth_hz=bw_hz,
                   antenna_size_m=0.1)
    req_tx_w = required_tx_power_for_capacity(p)
    # Also: required bandwidth if tx power capped at 1 W
    # Solve B log2(1+SNR_at_1W) = 500e6 via bisection on B
    def cap_at_bw(bw: float) -> float:
        p2 = LinkParams(distance_m=1_000_000.0, frequency_hz=f_hz,
                        tx_power_w=1.0, tx_gain_dbi=0.0, rx_gain_dbi=0.0,
                        rx_sensitivity_dbm=-100.0, bandwidth_hz=bw,
                        antenna_size_m=0.1)
        return evaluate_link(p2).shannon_capacity_bps

    lo, hi = 1.0, 1e12  # 1 Hz to 1 THz
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if cap_at_bw(mid) >= 500e6:
            hi = mid
        else:
            lo = mid
    req_bw = hi
    return {
        "frequency_hz": f_hz,
        "required_tx_power_w": req_tx_w,
        "required_tx_power_dbm": 10.0 * math.log10(req_tx_w) + 30.0,
        "required_bandwidth_hz": req_bw,
        "required_bandwidth_ghz": req_bw / 1e9,
    }


# ---------------------------------------------------------------------------
# D. Multi-hop store-and-forward
# ---------------------------------------------------------------------------
def multihop_analysis(num_hops: int, hop_km: float, f_hz: float, bw_hz: float,
                      tx_power_w: float, processing_ms_per_hop: float = 5.0,
                      ack_overhead_ms: float = 2.0) -> dict:
    """
    Multi-hop A->B->C->... Each hop is `hop_km` km. Per-hop:
      - propagation delay = hop_km / c
      - processing delay = processing_ms_per_hop
      - ack overhead = ack_overhead_ms (stop-and-wait per hop, pessimistic)
    End-to-end:
      - one-way latency = num_hops * (prop + proc) + (num_hops-1)*ack
      - throughput = per-hop capacity (bottleneck = min hop capacity)
      - reliability = (per-hop success prob)^num_hops
    Per-hop success prob from SNR: p = 1 - BER approximation.
      Use simple model: p_success = 1/(1+exp(-(SNR-10)/3))  (logistic, SNR in dB)
    """
    hop_m = hop_km * 1000.0
    p = LinkParams(distance_m=hop_m, frequency_hz=f_hz, tx_power_w=tx_power_w,
                   tx_gain_dbi=0.0, rx_gain_dbi=0.0,
                   rx_sensitivity_dbm=-100.0, bandwidth_hz=bw_hz,
                   antenna_size_m=0.1)
    r = evaluate_link(p)
    per_hop_capacity = r.shannon_capacity_bps
    per_hop_delay_ms = r.propagation_delay_ms + processing_ms_per_hop

    # Per-hop success probability (logistic around 10 dB SNR)
    snr_db = r.snr_db
    p_success = 1.0 / (1.0 + math.exp(-(snr_db - 10.0) / 3.0))
    p_success = max(0.0, min(1.0, p_success))
    reliability = p_success ** num_hops

    prop_total_ms = num_hops * r.propagation_delay_ms
    proc_total_ms = num_hops * processing_ms_per_hop
    ack_total_ms = (num_hops - 1) * ack_overhead_ms
    one_way_latency_ms = prop_total_ms + proc_total_ms + ack_total_ms
    rtt_ms = 2.0 * one_way_latency_ms

    # End-to-end throughput = per-hop capacity (store-and-forward, bottleneck)
    e2e_throughput_bps = per_hop_capacity

    return {
        "num_hops": num_hops, "hop_km": hop_km, "total_km": hop_km * num_hops,
        "frequency_hz": f_hz, "bandwidth_hz": bw_hz, "tx_power_w": tx_power_w,
        "per_hop_capacity_bps": per_hop_capacity,
        "per_hop_capacity_mbps": per_hop_capacity / 1e6,
        "per_hop_snr_db": snr_db,
        "per_hop_success_prob": p_success,
        "e2e_reliability": reliability,
        "prop_total_ms": prop_total_ms,
        "proc_total_ms": proc_total_ms,
        "ack_total_ms": ack_total_ms,
        "one_way_latency_ms": one_way_latency_ms,
        "rtt_ms": rtt_ms,
        "e2e_throughput_mbps": e2e_throughput_bps / 1e6,
        "meets_500m": e2e_throughput_bps >= 500e6,
        "meets_50ms_latency": one_way_latency_ms <= 50.0,
        "meets_20ms_latency": one_way_latency_ms <= 20.0,
    }


# ---------------------------------------------------------------------------
# E. Reliability / packet loss vs SNR (per hop)
# ---------------------------------------------------------------------------
def reliability_vs_snr() -> List[dict]:
    rows: List[dict] = []
    for snr_db in (-20, -15, -10, -5, 0, 5, 10, 15, 20, 30):
        p_success = 1.0 / (1.0 + math.exp(-(snr_db - 10.0) / 3.0))
        p_success = max(0.0, min(1.0, p_success))
        rows.append({
            "snr_db": snr_db,
            "per_hop_success": round(p_success, 6),
            "packet_loss_per_hop": round(1.0 - p_success, 6),
            "reliability_10_hops": round(p_success ** 10, 6),
            "reliability_100_hops": round(p_success ** 100, 6),
        })
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    out = {}

    # A. Max range for 500 Mbps across configs
    out["max_range_500mbps"] = []
    for f in (450e6, 900e6, 1.8e9, 2.4e9):
        for bw in (1e6, 10e6, 20e6, 100e6):
            for ptx in (0.2, 1.0, 10.0):
                res = max_range_for_capacity(f, bw, ptx)
                out["max_range_500mbps"].append({
                    "frequency_mhz": f / 1e6, "bandwidth_mhz": bw / 1e6,
                    "tx_power_w": ptx,
                    "max_range_km": round(res["max_range_km"], 4) if res.get("max_range_km") else None,
                    "capacity_at_max_bps": round(res.get("capacity_at_max_bps", res.get("capacity_at_lo_bps", 0)), 2),
                    "note": res.get("note", ""),
                })

    # B. Throughput at 1,000 km
    out["throughput_at_1000km"] = []
    for f in (450e6, 900e6, 1.8e9, 2.4e9, 5.8e9):
        for bw in (1e6, 10e6, 20e6, 100e6, 1e9):
            for ptx in (0.2, 10.0):
                res = throughput_at_1000km(f, bw, ptx)
                out["throughput_at_1000km"].append({
                    "frequency_mhz": f / 1e6, "bandwidth_mhz": bw / 1e6,
                    "tx_power_w": ptx, "fspl_db": round(res["fspl_db"], 1),
                    "rx_power_dbm": round(res["rx_power_dbm"], 2),
                    "snr_db": round(res["snr_db"], 2),
                    "capacity_mbps": round(res["capacity_mbps"], 8),
                    "util_vs_500m": round(res["utilization_vs_500m"], 10),
                    "prop_delay_ms": round(res["prop_delay_ms"], 3),
                })

    # C. Requirements for 500 Mbps at 1,000 km
    out["requirements_500m_at_1000km"] = []
    for f in (450e6, 900e6, 1.8e9):
        for bw in (20e6, 100e6, 1e9):
            res = requirements_for_500m_at_1000km(f, bw)
            out["requirements_500m_at_1000km"].append({
                "frequency_mhz": f / 1e6, "bandwidth_mhz": bw / 1e6,
                "required_tx_power_w": round(res["required_tx_power_w"], 6),
                "required_tx_power_dbm": round(res["required_tx_power_dbm"], 2),
                "required_bandwidth_ghz": round(res["required_bandwidth_ghz"], 6),
            })

    # D. Multi-hop (1,000 km hops, 900 MHz, 20 MHz, 0.2 W — typical smartphone)
    out["multihop_1000km_hops"] = []
    for nh in (1, 2, 3, 5, 10):
        res = multihop_analysis(nh, 1000.0, 900e6, 20e6, 0.2)
        out["multihop_1000km_hops"].append({
            "num_hops": res["num_hops"], "total_km": res["total_km"],
            "per_hop_capacity_mbps": round(res["per_hop_capacity_mbps"], 8),
            "per_hop_snr_db": round(res["per_hop_snr_db"], 2),
            "e2e_reliability": round(res["e2e_reliability"], 10),
            "one_way_latency_ms": round(res["one_way_latency_ms"], 3),
            "rtt_ms": round(res["rtt_ms"], 3),
            "e2e_throughput_mbps": round(res["e2e_throughput_mbps"], 8),
            "meets_500m": res["meets_500m"],
            "meets_50ms_latency": res["meets_50ms_latency"],
            "meets_20ms_latency": res["meets_20ms_latency"],
        })

    # E. Reliability vs SNR
    out["reliability_vs_snr"] = reliability_vs_snr()

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
