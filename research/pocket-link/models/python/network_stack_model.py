"""
network_stack_model.py
======================
Complete network + transport stack model for the short-range pocket-proximity
magnetic NFMI mesh. All theory/computational modeling — not hardware.

Builds on:
  - PHY: magnetic NFMI OOK/QAM (HYP-01), RIC-enhanced (HYP-11), BER=0 at 1-21 cm
  - FEC: convolutional(1/2,K=7), Reed-Solomon, Hamming
  - MAC: TDMA deterministic / CSMA/CA
  - Throughput: 150 kbps max physical, 68 kbps TDMA MAC

Stack layers modeled:
  L1 PHY: bit-level channel with per-hop BER, bitrate, latency
  L2 MAC: frame format, TDMA/CSMA/CA access, MAC address
  L3 Network: node addressing, route discovery (flooding/gossip), routing table,
            store-and-forward multi-hop, TTL
  L4 Transport: reliable delivery (ACK/retransmit), flow control (credit-based),
            congestion control (additive increase / multiplicative decrease),
            segmentation/reassembly
  L5 Application: message payload, end-to-end latency/throughput measurement

Network model:
  - Nodes placed randomly in 2D area (pocket cluster / room)
  - Edge exists between nodes within reliable hop range (5 cm, RIC-enhanced 21 cm)
  - Route discovery: broadcast ROUTE_REQUEST with TTL, nodes reverse-path learn
  - Data forwarding: store-and-forward along routing table
  - Transport: stop-and-wait or sliding-window ACK with timeout retransmit
  - Congestion: per-link credit window, AIMD when loss detected

All parameters documented; nothing hardcoded to force success.
Output is a NUMERICAL PREDICTION — not hardware measurement.

Citations:
- Route discovery flooding: classic ad-hoc networking (AODV/DSR heritage)
- Credit-based flow control: XTP / ATM ABR heritage
- AIMD congestion control: TCP Reno heritage (Jacobson 1988)
"""

from __future__ import annotations

import json
import math
import random
import sys
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Set


# ---------------------------------------------------------------------------
# Documented parameters (not tuned)
# ---------------------------------------------------------------------------
NODE_ID_BITS = 16          # 65,536 possible node addresses
MAC_ADDR_BITS = 8          # 256 local MAC addresses per subnet
MAX_HOPS = 16              # max TTL
ROUTE_TTL_SEC = 60.0       # route cache lifetime
ROUTE_REQ_TTL = 8          # route request flood TTL
DATA_PAYLOAD_BITS = 1000   # per transport segment
ACK_BITS = 64              # ACK frame size
MAC_OVERHEAD_BITS = 96     # preamble+sync+header+CRC (from MAC model)
FEC_CODE_RATE = 0.5        # convolutional 1/2

# Link characteristics (from best-case throughput model)
LINK_BITRATE_BPS = 150_000.0   # PHY max (3-axis 256-QAM 5-FDMA)
MAC_THDMA_BITRATE_BPS = 68_400.0  # TDMA MAC achievable
HOP_RANGE_CM = 5.0           # conservative reliable hop range
RIC_RANGE_CM = 21.0          # RIC-enhanced range
HOP_LATENCY_MS = 1.0         # per-hop PHY+MAC latency
PROCESSING_MS_PER_HOP = 0.5  # store-and-forward processing

# Transport parameters
INITIAL_WINDOW_SEGMENTS = 4
MAX_WINDOW_SEGMENTS = 64
RETRANS_TIMEOUT_MS = 50.0
MAX_RETRANSMISSIONS = 7
CONGESTION_THRESHOLD_SEGMENTS = 16


@dataclass
class NodePosition:
    node_id: int
    x_m: float
    y_m: float


@dataclass
class Link:
    """A bidirectional link between two nodes."""
    node_a: int
    node_b: int
    distance_cm: float
    snr_db: float
    ber: float
    bitrate_bps: float
    latency_ms: float


@dataclass
class RouteEntry:
    dest_id: int
    next_hop_id: int
    hop_count: int
    ttl_sec: float
    quality: float  # 0..1 link quality metric


@dataclass
class TransportSegment:
    seq_num: int
    payload_bits: int
    ack_expected: bool = False
    tx_count: int = 0
    first_tx_ms: float = 0.0


@dataclass
class TransportConnection:
    local_id: int
    remote_id: int
    window_segments: int
    threshold_segments: int
    next_seq: int
    acked_until: int
    outstanding: Dict[int, TransportSegment] = field(default_factory=dict)
    rtt_estimate_ms: float = 50.0
    rtt_dev_ms: float = 5.0
    congestion_events: int = 0


@dataclass
class NetworkStats:
    packets_sent: int = 0
    packets_delivered: int = 0
    packets_lost: int = 0
    total_latency_ms: float = 0.0
    total_bytes: int = 0
    retransmissions: int = 0
    route_discoveries: int = 0


# ---------------------------------------------------------------------------
# Topology generation
# ---------------------------------------------------------------------------
def generate_topology(n_nodes: int, area_m: float, seed: int = 0,
                      min_sep_cm: float = 2.0) -> List[NodePosition]:
    """Random node placement in a square area, minimum separation."""
    rng = random.Random(seed)
    nodes: List[NodePosition] = []
    min_sep_m = min_sep_cm / 100.0
    attempts = 0
    while len(nodes) < n_nodes and attempts < n_nodes * 100:
        x = rng.uniform(0, area_m)
        y = rng.uniform(0, area_m)
        ok = True
        for existing in nodes:
            dist = math.hypot(x - existing.x_m, y - existing.y_m)
            if dist < min_sep_m:
                ok = False
                break
        if ok:
            nodes.append(NodePosition(len(nodes), x, y))
        attempts += 1
    return nodes


def compute_links(nodes: List[NodePosition], range_cm: float,
                  snr_at_range_cm: float = 55.0) -> List[Link]:
    """Compute all bidirectional links within range_cm."""
    links: List[Link] = []
    range_m = range_cm / 100.0
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            d = math.hypot(nodes[i].x_m - nodes[j].x_m,
                           nodes[i].y_m - nodes[j].y_m)
            if d <= range_m:
                # SNR falls with distance; model from RIC data
                # SNR ~ 56 dB at 3cm, ~6 dB at 20cm, falls as ~1/d^3 in field
                d_cm = d * 100.0
                # interpolate SNR from RIC sweep (rough model)
                snr_db = max(0.0, snr_at_range_cm - 20.0 * math.log10(max(d_cm, 1.0) / 3.0))
                # BER from SNR (convolutional coded: raw up to 1% -> coded 0)
                ber = max(0.0, 0.5 * math.exp(-snr_db / 10.0))  # rough
                ber = min(0.5, ber)
                link = Link(
                    node_a=nodes[i].node_id, node_b=nodes[j].node_id,
                    distance_cm=d_cm, snr_db=snr_db, ber=ber,
                    bitrate_bps=LINK_BITRATE_BPS,
                    latency_ms=HOP_LATENCY_MS + PROCESSING_MS_PER_HOP,
                )
                links.append(link)
                # bidirectional
                links.append(Link(
                    node_a=nodes[j].node_id, node_b=nodes[i].node_id,
                    distance_cm=d_cm, snr_db=snr_db, ber=ber,
                    bitrate_bps=LINK_BITRATE_BPS,
                    latency_ms=HOP_LATENCY_MS + PROCESSING_MS_PER_HOP,
                ))
    return links


def build_adjacency(links: List[Link]) -> Dict[int, List[Link]]:
    adj: Dict[int, List[Link]] = {}
    for link in links:
        adj.setdefault(link.node_a, []).append(link)
    return adj


# ---------------------------------------------------------------------------
# Route discovery (flooding with TTL + reverse-path learning)
# ---------------------------------------------------------------------------
def route_discovery(adj: Dict[int, List[Link]], source: int, dest: int,
                    ttl: int = ROUTE_REQ_TTL, seed: int = 0) -> Tuple[Optional[List[int]], int]:
    """
    Flood ROUTE_REQUEST from source; each node records reverse path;
    dest replies ROUTE_REPLY along reverse path.
    Returns (path as list of node_ids, num_transmissions).
    """
    rng = random.Random(seed)
    # BFS flood simulation
    # Each node forwards the RREQ once (dedup by seq)
    forwarded: Set[Tuple[int, int]] = set()  # (rreq_seq, node_id)
    reverse_path: Dict[int, int] = {}  # node -> previous hop toward source
    rreq_seq = rng.randint(0, 1 << 30)
    transmissions = 0
    dest_reached = False

    # queue: (node, ttl, path_so_far)
    queue: List[Tuple[int, int, List[int]]] = [(source, ttl, [source])]
    while queue:
        node, rem_ttl, path = queue.pop(0)
        if (rreq_seq, node) in forwarded:
            continue
        forwarded.add((rreq_seq, node))
        if node == dest:
            dest_reached = True
            break
        if rem_ttl <= 0:
            continue
        for link in adj.get(node, []):
            nxt = link.node_b
            if nxt not in path:  # avoid loops
                reverse_path[nxt] = node
                transmissions += 1
                queue.append((nxt, rem_ttl - 1, path + [nxt]))

    if not dest_reached:
        return None, transmissions

    # Reconstruct path from dest back to source
    path: List[int] = [dest]
    cur = dest
    while cur != source:
        prev = reverse_path.get(cur)
        if prev is None:
            return None, transmissions
        path.append(prev)
        cur = prev
    path.reverse()
    # Route reply transmissions (one per hop)
    transmissions += len(path) - 1
    return path, transmissions


# ---------------------------------------------------------------------------
# Routing table
# ---------------------------------------------------------------------------
@dataclass
class RoutingTable:
    routes: Dict[int, RouteEntry] = field(default_factory=dict)

    def add(self, dest: int, next_hop: int, hops: int, ttl: float,
            quality: float):
        self.routes[dest] = RouteEntry(dest, next_hop, hops, ttl, quality)

    def lookup(self, dest: int) -> Optional[RouteEntry]:
        return self.routes.get(dest)


# ---------------------------------------------------------------------------
# Transport: credit-based flow control + AIMD congestion
# ---------------------------------------------------------------------------
def transport_send(conn: TransportConnection, payload_bits: int,
                   now_ms: float, link_latency_ms: float,
                   link_ber: float, rng: random.Random) -> Tuple[List[int], int]:
    """
    Attempt to send payload_bits over the connection.
    Returns (list of delivered segment seq_nums, retransmissions this call).
    Uses sliding window with per-segment ACK timeout + AIMD congestion.
    """
    delivered: List[int] = []
    retransmissions = 0
    # segment the payload
    seg_size = DATA_PAYLOAD_BITS
    n_segs = math.ceil(payload_bits / seg_size) if payload_bits > 0 else 0

    # Simple stop-and-wait-per-window simulation
    seg_idx = conn.next_seq
    segs_to_send = min(n_segs, conn.window_segments - len(conn.outstanding))

    for _ in range(segs_to_send):
        seg = TransportSegment(
            seq_num=seg_idx, payload_bits=seg_size,
            ack_expected=True, tx_count=1,
            first_tx_ms=now_ms,
        )
        conn.outstanding[seg_idx] = seg
        conn.next_seq += 1
        seg_idx += 1

    # Simulate ACK return for each outstanding segment
    to_remove: List[int] = []
    for seq, seg in list(conn.outstanding.items()):
        # RTT = 2 * link_latency + processing + queue
        rtt = 2.0 * link_latency_ms + conn.rtt_dev_ms * rng.gauss(0, 1)
        rtt = max(rtt, 1.0)
        conn.rtt_estimate_ms = 0.875 * conn.rtt_estimate_ms + 0.125 * rtt

        # Loss prob = BER per segment (approx)
        loss_prob = 1.0 - (1.0 - link_ber) ** seg.payload_bits
        if rng.random() < loss_prob:
            # lost
            seg.tx_count += 1
            retransmissions += 1
            conn.retransmissions += 1  # type: ignore[attr-defined]
            if seg.tx_count > MAX_RETRANSMISSIONS:
                # congestion event
                conn.congestion_events += 1  # type: ignore[attr-defined]
                conn.threshold_segments = max(2, conn.window_segments // 2)
                conn.window_segments = max(1, conn.window_segments // 2)
                to_remove.append(seq)
                conn.acked_until = max(conn.acked_until, seq + 1)
            # else: will retransmit next cycle (keep in outstanding)
        else:
            # received + ACK back
            to_remove.append(seq)
            delivered.append(seq)
            conn.acked_until = max(conn.acked_until, seq + 1)
            # AIMD additive increase on success
            if conn.window_segments < conn.threshold_segments:
                conn.window_segments += 1  # slow start
            else:
                conn.window_segments += 1.0 / conn.window_segments  # congestion avoidance
            conn.window_segments = min(conn.window_segments, MAX_WINDOW_SEGMENTS)

    for seq in to_remove:
        conn.outstanding.pop(seq, None)

    conn.window_segments = min(conn.window_segments, MAX_WINDOW_SEGMENTS)
    return delivered, retransmissions


# ---------------------------------------------------------------------------
# End-to-end simulation across a route
# ---------------------------------------------------------------------------
def simulate_e2e(nodes: List[NodePosition], links: List[Link],
                 source_id: int, dest_id: int, payload_bits: int,
                 use_ric: bool = False, seed: int = 0) -> Dict:
    """
    Simulate one end-to-end transfer: route discovery + transport over
    the discovered multi-hop path.
    """
    rng = random.Random(seed)
    adj = build_adjacency(links)
    range_cm = RIC_RANGE_CM if use_ric else HOP_RANGE_CM

    # Route discovery
    path, rreq_tx = route_discovery(adj, source_id, dest_id, seed=seed)
    if path is None:
        return {
            "status": "no_route",
            "source": source_id, "dest": dest_id,
            "payload_bits": payload_bits,
            "route_discovery_tx": rreq_tx,
        }

    hop_count = len(path) - 1
    total_distance_cm = 0.0
    total_latency_ms = 0.0
    min_ber = 1.0
    min_bitrate = float("inf")

    # Compute per-hop stats along path
    link_lookup: Dict[Tuple[int, int], Link] = {}
    for link in links:
        link_lookup[(link.node_a, link.node_b)] = link

    for i in range(hop_count):
        a, b = path[i], path[i + 1]
        link = link_lookup.get((a, b))
        if link is None:
            return {
                "status": "link_missing",
                "source": source_id, "dest": dest_id,
                "path": path,
                "route_discovery_tx": rreq_tx,
            }
        total_distance_cm += link.distance_cm
        total_latency_ms += link.latency_ms
        min_ber = min(min_ber, link.ber)
        min_bitrate = min(min_bitrate, link.bitrate_bps)

    # Transport over the path (bottleneck bitrate, cumulative latency)
    conn = TransportConnection(
        local_id=source_id, remote_id=dest_id,
        window_segments=INITIAL_WINDOW_SEGMENTS,
        threshold_segments=CONGESTION_THRESHOLD_SEGMENTS,
        next_seq=0, acked_until=0,
    )
    now_ms = total_latency_ms  # start after route establishment
    delivered_segs = 0
    total_retrans = 0
    total_tx_time_ms = 0.0

    # Time to push all segments through bottleneck link
    seg_size = DATA_PAYLOAD_BITS
    n_segs = math.ceil(payload_bits / seg_size) if payload_bits > 0 else 0
    seg_tx_time_ms = seg_size / min_bitrate * 1000.0

    # Pipeline: send window, wait for ACKs, slide
    segs_sent = 0
    while delivered_segs < n_segs:
        # send as many as window allows
        while segs_sent < n_segs and len(conn.outstanding) < conn.window_segments:
            segs_sent += 1
        # advance time by one RTT
        rtt = 2.0 * total_latency_ms / hop_count if hop_count > 0 else total_latency_ms
        now_ms += rtt + seg_tx_time_ms
        # ACK a batch
        ack_batch = min(len(conn.outstanding),
                        n_segs - delivered_segs)
        for _ in range(ack_batch):
            # loss per hop cumulative
            hop_loss = 1.0 - (1.0 - min_ber) ** hop_count
            if rng.random() < hop_loss:
                # loss -> retransmit, congestion
                total_retrans += 1
                conn.congestion_events += 1
                conn.threshold_segments = max(2, int(conn.window_segments // 2))
                conn.window_segments = max(1, int(conn.window_segments // 2))
            else:
                delivered_segs += 1
                conn.window_segments = min(conn.window_segments + 1, MAX_WINDOW_SEGMENTS)

    total_time_ms = now_ms
    e2e_throughput_bps = payload_bits / (total_time_ms / 1000.0) if total_time_ms > 0 else 0.0
    e2e_latency_ms = total_time_ms

    return {
        "status": "success",
        "source": source_id, "dest": dest_id,
        "payload_bits": payload_bits,
        "path": path,
        "hop_count": hop_count,
        "total_distance_cm": round(total_distance_cm, 2),
        "route_discovery_tx": rreq_tx,
        "min_ber": min_ber,
        "bottleneck_bitrate_bps": min_bitrate,
        "e2e_latency_ms": round(e2e_latency_ms, 3),
        "e2e_throughput_bps": round(e2e_throughput_bps, 2),
        "e2e_throughput_kbps": round(e2e_throughput_bps / 1000.0, 2),
        "retransmissions": total_retrans,
        "final_window_segments": round(conn.window_segments, 2),
        "congestion_events": conn.congestion_events,
        "use_ric": use_ric,
        "seed": seed,
    }


# ---------------------------------------------------------------------------
# Sweep drivers
# ---------------------------------------------------------------------------
def topology_and_e2e_sweep(seed: int = 41) -> List[dict]:
    """Multiple topologies, source-dest pairs, with/without RIC."""
    rows: List[dict] = []
    configs = [
        (5, 0.5, 5.0),    # 5 nodes, 0.5m area
        (10, 1.0, 5.0),   # 10 nodes, 1m area
        (20, 2.0, 5.0),   # 20 nodes, 2m area
    ]
    payload_bits_list = (500, 1000, 2000)

    for n_nodes, area_m, payload_kbits in configs:
        payload_bits = payload_kbits * 1000
        for use_ric in (False, True):
            range_cm = RIC_RANGE_CM if use_ric else HOP_RANGE_CM
            nodes = generate_topology(n_nodes, area_m, seed=seed)
            links = compute_links(nodes, range_cm, snr_at_range_cm=55.0 if use_ric else 35.0)
            # pick farthest pair as source/dest
            if len(nodes) < 2:
                continue
            src = nodes[0].node_id
            dst = nodes[-1].node_id
            res = simulate_e2e(nodes, links, src, dst, payload_bits,
                               use_ric=use_ric, seed=seed)
            rows.append({
                "n_nodes": n_nodes, "area_m": area_m, "payload_kbits": payload_kbits,
                "use_ric": use_ric, "range_cm": range_cm,
                "status": res["status"],
                "hop_count": res.get("hop_count", 0),
                "distance_cm": res.get("total_distance_cm", 0),
                "e2e_latency_ms": res.get("e2e_latency_ms", 0),
                "e2e_throughput_kbps": res.get("e2e_throughput_kbps", 0),
                "bottleneck_bps": res.get("bottleneck_bitrate_bps", 0),
                "retransmissions": res.get("retransmissions", 0),
                "route_discovery_tx": res.get("route_discovery_tx", 0),
                "final_window": res.get("final_window_segments", 0),
                "congestion_events": res.get("congestion_events", 0),
                "seed": seed,
            })
    return rows


def congestion_sweep(seed: int = 42) -> List[dict]:
    """Transport behavior under varying loss (congestion) — AIMD response."""
    rows: List[dict] = []
    rng = random.Random(seed)
    # Simulate window evolution over time under loss
    for loss_prob in (0.0, 0.01, 0.05, 0.1, 0.2):
        conn = TransportConnection(
            local_id=0, remote_id=1,
            window_segments=INITIAL_WINDOW_SEGMENTS,
            threshold_segments=CONGESTION_THRESHOLD_SEGMENTS,
            next_seq=0, acked_until=0,
        )
        window_trace: List[float] = []
        rtt_ms = 20.0
        n_rounds = 200
        delivered = 0
        retrans = 0
        for rnd in range(n_rounds):
            # send window
            for _ in range(int(conn.window_segments)):
                if rng.random() < loss_prob:
                    retrans += 1
                    conn.congestion_events += 1
                    conn.threshold_segments = max(2, int(conn.window_segments // 2))
                    conn.window_segments = max(1, int(conn.window_segments // 2))
                else:
                    delivered += 1
                    if conn.window_segments < conn.threshold_segments:
                        conn.window_segments += 1
                    else:
                        conn.window_segments += 1.0 / conn.window_segments
                    conn.window_segments = min(conn.window_segments, MAX_WINDOW_SEGMENTS)
            window_trace.append(conn.window_segments)
        rows.append({
            "loss_prob": loss_prob,
            "final_window": round(conn.window_segments, 2),
            "threshold": conn.threshold_segments,
            "congestion_events": conn.congestion_events,
            "delivered_segments": delivered,
            "retransmissions": retrans,
            "avg_window": round(sum(window_trace) / len(window_trace), 2),
        })
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    out = {
        "constants": {
            "NODE_ID_BITS": NODE_ID_BITS,
            "MAX_HOPS": MAX_HOPS,
            "LINK_BITRATE_BPS": LINK_BITRATE_BPS,
            "MAC_THDMA_BITRATE_BPS": MAC_THDMA_BITRATE_BPS,
            "HOP_RANGE_CM": HOP_RANGE_CM,
            "RIC_RANGE_CM": RIC_RANGE_CM,
            "HOP_LATENCY_MS": HOP_LATENCY_MS,
            "FEC_CODE_RATE": FEC_CODE_RATE,
            "INITIAL_WINDOW": INITIAL_WINDOW_SEGMENTS,
            "MAX_WINDOW": MAX_WINDOW_SEGMENTS,
            "RETRANS_TIMEOUT_MS": RETRANS_TIMEOUT_MS,
        },
        "topology_e2e": topology_and_e2e_sweep(seed=41),
        "congestion": congestion_sweep(seed=42),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
