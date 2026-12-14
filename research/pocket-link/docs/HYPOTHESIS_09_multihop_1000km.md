# HYPOTHESIS HYP-09 — MULTI-HOP STORE-AND-FORWARD AT 1,000 KM HOPS: FAILS RELIABILITY & THROUGHPUT

## 1. Falsifiable hypothesis
**HYP-09:** Multi-hop store-and-forward (A→B→C→D, each hop ~1,000 km) can extend the network beyond 1,000 km while meeting end-to-end throughput (~500 Mbps) and latency (<20 ms one-way / 50 ms max) targets.

**Null hypothesis H0-09:** Multi-hop compounds per-hop failure: each 1,000 km hop has SNR far below usable (−27.6 dB at smartphone-realistic 0.2 W/20 MHz/900 MHz), so per-hop reliability ≈ 0 and end-to-end reliability = p^N → 0. Latency accumulates linearly with hops. Throughput is bottlenecked by the worst hop (~0.05 Mbps), far below 500 Mbps.

**Falsification condition:** If end-to-end reliability < 0.99 OR throughput < 500 Mbps OR one-way latency > 50 ms for any hop count ≥ 1, HYP-09 is rejected for the targets.

## 2. Physical mechanism and assumptions

Mechanism: store-and-forward relaying. Node receives, demodulates, buffers, re-transmits to next node. Each hop is an independent 1,000 km link.

Assumptions (documented, not tuned):
- A1. Each hop: 900 MHz, 20 MHz BW, 0.2 W tx, 0 dBi gain (smartphone-realistic).
- A2. Per-hop processing delay 5 ms, ACK overhead 2 ms (stop-and-wait, pessimistic).
- A3. Per-hop success probability from SNR via logistic: p = 1/(1+e^(-(SNR-10)/3)).
- A4. End-to-end reliability = p_success^num_hops (independent hops).
- A5. Throughput = per-hop capacity (bottleneck = min hop).
- A6. Latency = num_hops × (propagation + processing) + (num_hops−1) × ACK.

## 3. Supporting and contradicting evidence

Supporting (multi-hop is a real networking technique):
- Store-and-forward routing is standard in delay-tolerant and mesh networks.
- Underwater acoustic review (Nature Reviews EE): "relaying as a way of conserving not only power but bandwidth" — 100 km single hop ~1 kHz BW, 10 relay hops of 10 km ~10 kHz BW. Shows multi-hop trades hop count for bandwidth, but each hop still needs viable SNR.

Contradicting (our link budget):
- Each 1,000 km hop at 0.2 W/20 MHz/900 MHz: SNR = −27.6 dB, capacity = 0.05 Mbps, per-hop reliability = 3.7×10⁻⁶.
- End-to-end reliability at 10 hops = (3.7×10⁻⁶)^10 ≈ 0.
- Latency at 10 hops = 101 ms one-way (over 50 ms max).

## 4. Mathematical model
`models/python/achievable_envelope.py` — `multihop_analysis()`.

## 5. Executed results (900 MHz, 20 MHz, 0.2 W, 1,000 km hops)
| Hops | Total km | Per-hop capacity | Per-hop SNR | Per-hop reliability | E2E reliability | One-way latency | RTT | Meets 500 Mbps? | Meets 50 ms? |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1,000 | 0.05 Mbps | −27.6 dB | 3.7×10⁻⁶ | 3.7×10⁻⁶ | 8.3 ms | 16.7 ms | NO | YES |
| 2 | 2,000 | 0.05 Mbps | −27.6 dB | 3.7×10⁻⁶ | ≈0 | 18.7 ms | 37.3 ms | NO | YES |
| 3 | 3,000 | 0.05 Mbps | −27.6 dB | 3.7×10⁻⁶ | ≈0 | 29.0 ms | 58.0 ms | NO | YES |
| 5 | 5,000 | 0.05 Mbps | −27.6 dB | 3.7×10⁻⁶ | ≈0 | 49.7 ms | 99.4 ms | NO | YES |
| 10 | 10,000 | 0.05 Mbps | −27.6 dB | 3.7×10⁻⁶ | ≈0 | 101.4 ms | 202.7 ms | NO | NO |

## 6. Classification: REJECTED

HYP-09 is **rejected**. Multi-hop does NOT rescue the targets:
- **Throughput:** bottlenecked at 0.05 Mbps per hop = 0.01% of 500 Mbps target. Adding hops does not increase per-hop capacity.
- **Reliability:** per-hop reliability 3.7×10⁻⁶ → end-to-end ≈ 0 for any hop count ≥ 2. A single hop already has ~100% packet loss.
- **Latency:** propagation (3.3 ms/hop) + processing accumulates; 10 hops = 101 ms one-way > 50 ms max.
- Multi-hop trades hop count for bandwidth (as the acoustic literature notes), but each hop must first be viable — and none is at 1,000 km / smartphone power.

Multi-hop only helps if each hop is already reliable and high-throughput. At 1,000 km hops, they are neither.

## 7. Honest trade-off statement
- Shorter hops = higher per-hop SNR/capacity but more hops (more latency, more reliability compounding).
- Longer hops = fewer hops but each hop below usable SNR.
- There is NO hop count that simultaneously gives 500 Mbps, <50 ms, and high reliability at smartphone power levels. The fundamental limit is per-hop capacity at 1,000 km (~0.05 Mbps), which multi-hop cannot amplify.
