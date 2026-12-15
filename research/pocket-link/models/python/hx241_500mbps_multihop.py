"""
hx241_500mbps_multihop.py
=========================
Multi-hop store-and-forward analysis at the exact HX-241 targets:

  * Direct range per hop:       >= 1,000 km (A -> B -> C -> D extends network)
  * Throughput:                 ~500 Mbps end-to-end
  * One-way latency:            < 20 ms target, 50 ms max
  * Round-trip time:              distinguished from one-way

Key engineering insight tested here: multi-hop does NOT amplify per-hop
capacity. End-to-end throughput = bottleneck hop capacity. End-to-end
reliability = (per-hop success probability)^N — compounds failure.
End-to-end latency = N * (propagation + processing + ACK overhead) — grows
linearly with hops.

Per-hop link model: far-field EM Friis + Shannon (the only regime reaching
km). Smartphone limits: 0.2 W tx (23 dBm), 0 dBi antenna, 10 cm scale.

Two scenarios:
  S1. 1,000 km hops at smartphone-realistic (900 MHz, 20 MHz, 0.2 W)
  S2. 1,000 km hops at optimistic (450 MHz, 1 GHz BW, 10 W)

For each hop count N in {1, 2, 3, 5, 10, 20, 50, 100}:
  - per-hop capacity (Mbps)
  - per-hop SNR (dB) and success probability
  - end-to-end reliability
  - one-way latency (ms) and RTT (ms)
  - end-to-end throughput (Mbps)
  - meets_500m, meets_50ms, meets_20ms flags

Per-hop success probability model: logistic around 10 dB SNR:
    p_success = 1 / (1 + exp(-(SNR - 10) / 3))
This is a smooth, monotonic, defensible model — not tuned to force success.

Conclusions expected:
  - Per-hop capacity at 1000 km << 500 Mbps (0.01-10 Mbps depending on BW/power)
  - Multi-hop cannot raise per-hop capacity above the single-hop value
  - Reliability collapses exponentially with hops at low SNR
  - Latency exceeds 50 ms at just a few hops (propagation 3.3 ms/hop +
    processing)

All constants legitimate; parameters swept, not tuned. NUMERICAL
PREDICTION only — not hardware measurement.

Citations:
- Friis transmission equation, Shannon-Hartley theorem — standard EM / info theory
- Store-and-forward multi-hop latency/throughput — standard networking
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from typing import List


# ---------------------------------------------------------------------------
# Legitimate physical constants (not tuned)
# ---------------------------------------------------------------------------
C_MPS = 299_792_458.0          # speed of light, m/s
K_BOLTZMANN = 1.380649e-23     # Boltzmann constant, J/K
TEMP_K = 290.0                 # noise temperature, K

TARGET_RANGE_KM = 1_000.0
TARGET_CAPACITY_BPS = 500e6
TARGET_LATENCY_GOAL_MS = 20.0
TARGET_LATENCY_MAX_MS = 50.0

PHONE_TX_POWER_TYP_W = 0.2     # 23 dBm typical cellular max
PHONE_TX_POWER_MAX_W = 1.0     # 30 dBm absolute max
PHONE_ANTENNA_GAIN_DBI = 0.0
PHONE_ANTENNA_SIZE_M = 0.1


@dataclass
class HopParams:
    distance_km: float
    frequency_hz: float
    bandwidth_hz: float
    tx_power_w: float
    tx_gain_dbi: float
    rx_gain_dbi: float
    processing_ms_per_hop: float
    ack_overhead_ms: float


@dataclass
class HopResult:
    distance_km: float
    frequency_mhz: float
    bandwidth_mhz: float
    tx_power_w: float
    fspl_db: float
    rx_power_dbm: float
    noise_dbm: float
    snr_db: float
    capacity_bps: float
    capacity_mbps: float


@dataclass
class MultihopResult:
    num_hops: int
    hop_km: float
    total_km: float
    per_hop_capacity_mbps: float
    per_hop_snr_db: float
    per_hop_success_prob: float
    e2e_reliability: float
    prop_total_ms: float
    proc_total_ms: float
    ack_total_ms: float
    one_way_latency_ms: float
    rtt_ms: float
    e2e_throughput_mbps: float
    meets_500m: bool
    meets_50ms_latency: bool
    meets_20ms_latency: bool


# ---------------------------------------------------------------------------
# Core computations
# ---------------------------------------------------------------------------
def wavelength(f_hz: float) -> float:
    return C_MPS / f_hz


def fspl_db(d_m: float, f_hz: float) -> float:
    lam = wavelength(f_hz)
    return 20.0 * math.log10(4.0 * math.pi * d_m / lam)


def thermal_noise_dbm(bandwidth_hz: float) -> float:
    noise_w = K_BOLTZMANN * TEMP_K * bandwidth_hz
    return 10.0 * math.log10(noise_w) + 30.0


def evaluate_hop(p: HopParams) -> HopResult:
    d_m = p.distance_km * 1000.0
    fspl = fspl_db(d_m, p.frequency_hz)
    eirp_dbm = 10.0 * math.log10(p.tx_power_w) + 30.0 + p.tx_gain_dbi
    noise_dbm = thermal_noise_dbm(p.bandwidth_hz)
    rx_power_dbm = eirp_dbm + p.rx_gain_dbi - fspl
    snr_db = rx_power_dbm - noise_dbm
    snr_lin = 10.0 ** (snr_db / 10.0)
    capacity = p.bandwidth_hz * math.log2(1.0 + snr_lin)
    return HopResult(
        distance_km=p.distance_km, frequency_mhz=p.frequency_hz / 1e6,
        bandwidth_mhz=p.bandwidth_hz / 1e6, tx_power_w=p.tx_power_w,
        fspl_db=fspl, rx_power_dbm=rx_power_dbm, noise_dbm=noise_dbm,
        snr_db=snr_db, capacity_bps=capacity,
        capacity_mbps=capacity / 1e6)


def per_hop_success_probability(snr_db: float) -> float:
    """
    Per-hop packet success probability vs SNR. Logistic centered at 10 dB
    SNR (typical threshold for robust demodulation), slope 3 dB.
    Smooth, monotonic, defensible — not tuned to force a desired outcome.
    Clamped to [0, 1].
    """
    p = 1.0 / (1.0 + math.exp(-(snr_db - 10.0) / 3.0))
    return max(0.0, min(1.0, p))


def evaluate_multihop(num_hops: int, hop_km: float, f_hz: float,
                      bw_hz: float, tx_power_w: float,
                      processing_ms_per_hop: float = 5.0,
                      ack_overhead_ms: float = 2.0) -> MultihopResult:
    """Store-and-forward multi-hop: A -> B -> C -> ... (num_hops hops).

    Per-hop:
      - propagation delay = hop_km / c
      - processing delay = processing_ms_per_hop
      - ACK overhead = ack_overhead_ms (stop-and-wait per hop, pessimistic)
    End-to-end:
      - one-way latency = N*(prop + proc) + (N-1)*ACK
      - RTT = 2 * one-way
      - throughput = per-hop capacity (bottleneck = min hop capacity;
        store-and-forward does not amplify)
      - reliability = (per-hop success)^N
    """
    p = HopParams(distance_km=hop_km, frequency_hz=f_hz,
                  bandwidth_hz=bw_hz, tx_power_w=tx_power_w,
                  tx_gain_dbi=PHONE_ANTENNA_GAIN_DBI,
                  rx_gain_dbi=PHONE_ANTENNA_GAIN_DBI,
                  processing_ms_per_hop=processing_ms_per_hop,
                  ack_overhead_ms=ack_overhead_ms)
    hop = evaluate_hop(p)
    p_success = per_hop_success_probability(hop.snr_db)
    reliability = p_success ** num_hops

    prop_total_ms = num_hops * (hop_km * 1000.0 / C_MPS * 1000.0)
    proc_total_ms = num_hops * processing_ms_per_hop
    ack_total_ms = (num_hops - 1) * ack_overhead_ms
    one_way_latency_ms = prop_total_ms + proc_total_ms + ack_total_ms
    rtt_ms = 2.0 * one_way_latency_ms

    # End-to-end throughput = per-hop capacity (bottleneck hop).
    # Store-and-forward: each hop retransmits; no capacity multiplication.
    e2e_throughput_bps = hop.capacity_bps

    return MultihopResult(
        num_hops=num_hops, hop_km=hop_km, total_km=hop_km * num_hops,
        per_hop_capacity_mbps=hop.capacity_mbps,
        per_hop_snr_db=hop.snr_db,
        per_hop_success_prob=p_success,
        e2e_reliability=reliability,
        prop_total_ms=prop_total_ms,
        proc_total_ms=proc_total_ms,
        ack_total_ms=ack_total_ms,
        one_way_latency_ms=one_way_latency_ms,
        rtt_ms=rtt_ms,
        e2e_throughput_mbps=e2e_throughput_bps / 1e6,
        meets_500m=e2e_throughput_bps >= TARGET_CAPACITY_BPS,
        meets_50ms_latency=one_way_latency_ms <= TARGET_LATENCY_MAX_MS,
        meets_20ms_latency=one_way_latency_ms <= TARGET_LATENCY_GOAL_MS,
    )


# ---------------------------------------------------------------------------
# Sweep drivers
# ---------------------------------------------------------------------------
def sweep_hop_counts(scenario: str) -> List[dict]:
    """Vary hop count N for a fixed per-hop configuration."""
    rows: List[dict] = []
    if scenario == "smartphone_realistic":
        # 900 MHz, 20 MHz BW, 0.2 W — typical smartphone cellular
        f_hz, bw_hz, ptx_w = 900e6, 20e6, PHONE_TX_POWER_TYP_W
    elif scenario == "optimistic":
        # 450 MHz, 1 GHz BW, 10 W — optimistic upper bound, not phone-realistic
        f_hz, bw_hz, ptx_w = 450e6, 1e9, PHONE_TX_POWER_MAX_W * 10.0
    else:
        raise ValueError(f"unknown scenario {scenario}")

    for n in (1, 2, 3, 5, 10, 20, 50, 100):
        res = evaluate_multihop(n, TARGET_RANGE_KM, f_hz, bw_hz, ptx_w)
        rows.append({
            "scenario": scenario,
            "frequency_mhz": f_hz / 1e6,
            "bandwidth_mhz": bw_hz / 1e6,
            "tx_power_w": ptx_w,
            "num_hops": res.num_hops,
            "total_km": res.total_km,
            "per_hop_capacity_mbps": round(res.per_hop_capacity_mbps, 8),
            "per_hop_snr_db": round(res.per_hop_snr_db, 2),
            "per_hop_success_prob": round(res.per_hop_success_prob, 6),
            "e2e_reliability": round(res.e2e_reliability, 10),
            "prop_total_ms": round(res.prop_total_ms, 3),
            "proc_total_ms": round(res.proc_total_ms, 3),
            "ack_total_ms": round(res.ack_total_ms, 3),
            "one_way_latency_ms": round(res.one_way_latency_ms, 3),
            "rtt_ms": round(res.rtt_ms, 3),
            "e2e_throughput_mbps": round(res.e2e_throughput_mbps, 8),
            "meets_500m": res.meets_500m,
            "meets_50ms_latency": res.meets_50ms_latency,
            "meets_20ms_latency": res.meets_20ms_latency,
        })
    return rows


def sweep_hop_distance_at_1hop() -> List[dict]:
    """Single hop: capacity vs hop distance (1 km to 10,000 km) to find
    the max distance at which 500 Mbps is even remotely close."""
    rows: List[dict] = []
    f_hz, bw_hz, ptx_w = 900e6, 20e6, PHONE_TX_POWER_TYP_W
    for d_km in (1, 5, 10, 50, 100, 200, 500, 750, 1000, 2000, 5000, 10000):
        res = evaluate_multihop(1, d_km, f_hz, bw_hz, ptx_w)
        rows.append({
            "hop_km": d_km,
            "frequency_mhz": f_hz / 1e6,
            "bandwidth_mhz": bw_hz / 1e6,
            "tx_power_w": ptx_w,
            "per_hop_capacity_mbps": round(res.per_hop_capacity_mbps, 8),
            "per_hop_snr_db": round(res.per_hop_snr_db, 2),
            "prop_delay_ms": round(res.prop_total_ms, 3),
            "meets_500m": res.meets_500m,
        })
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    out = {
        "constants": {
            "c_mps": C_MPS,
            "k_boltzmann": K_BOLTZMANN,
            "temp_k": TEMP_K,
            "target_range_km": TARGET_RANGE_KM,
            "target_capacity_bps": TARGET_CAPACITY_BPS,
            "target_latency_goal_ms": TARGET_LATENCY_GOAL_MS,
            "target_latency_max_ms": TARGET_LATENCY_MAX_MS,
        },
        "phone_limits": {
            "tx_power_typ_w": PHONE_TX_POWER_TYP_W,
            "tx_power_max_w": PHONE_TX_POWER_MAX_W,
            "antenna_gain_dbi": PHONE_ANTENNA_GAIN_DBI,
            "antenna_size_m": PHONE_ANTENNA_SIZE_M,
        },
        "engineering_insight": (
            "Multi-hop store-and-forward does NOT amplify per-hop capacity. "
            "End-to-end throughput = bottleneck hop capacity. Reliability = "
            "(per-hop success)^N. Latency grows linearly with hops."),
        "sweep_smartphone_realistic": sweep_hop_counts("smartphone_realistic"),
        "sweep_optimistic": sweep_hop_counts("optimistic"),
        "single_hop_capacity_vs_distance": sweep_hop_distance_at_1hop(),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
