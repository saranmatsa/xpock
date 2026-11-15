#!/usr/bin/env python3
"""
XPOCK — HX-241 Cell-Tower-Substitute Information Link

Real end-to-end information transmission using wave-structure modulation:

    payload bytes  →  bits  →  OAM charge on wave structure  →  physical
                                                    turbulence channel  →  receiver
                                                    OAM measurement  →  bits
                                                    →  recovered payload

This is what a cell tower does at the physical layer: information the receiver
does not already possess is encoded onto a physical wave (here, the orbital
angular momentum charge of an optical vortex), propagated through a channel,
and reconstructed at the receiver. XPOCK supplies the physical layer
(modulation, propagation, reception); HX-241 supplies the protocol framing.

Run with:  python examples/hx241_cell_tower_link.py

All simulations are mathematical models on a laptop. Results do not establish
physical feasibility — hardware would be required for experimental validation.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from xpock.core import WaveEvent, WaveField
from xpock.hx241.modulation import (
    ModulationDimension,
    ModulationScheme,
    WaveModulator,
)
from xpock.properties import SpatialMode, SpatialModeConfig
from xpock.wave_info.turbulence import TurbulenceConfig, TurbulenceModel


# ---------------------------------------------------------------------------
# Link configuration
# ---------------------------------------------------------------------------

GRID_X = np.linspace(-3, 3, 64)
GRID_Y = np.linspace(-3, 3, 64)
GRID_T = np.linspace(-3, 3, 32)
GRID = {"x": GRID_X, "y": GRID_Y, "z": np.array([0.0]), "t": GRID_T}

WAVELENGTH = 1.55e-6   # 1550 nm
DISTANCE_M = 100.0     # link distance
N_SCREENS = 5          # turbulence phase screens
SEED = 7               # reproducibility

# Information carrier: OAM (orbital angular momentum) charge.
# 4 well-separated states 0,1,2,3 -> 2 bits per symbol.
# Measurements: charge 0 -> 0.0000, 1 -> 0.9977, 2 -> 1.9932, 3 -> 2.9865,
# so adjacent states are ~1.0 apart with ~0.01 measurement error.
OAM_STATES = [0, 1, 2, 3]
BITS_PER_SYMBOL = 2  # log2(4)


def bits_to_oam(bits: str) -> int:
    """Map 2 bits to an OAM charge."""
    return OAM_STATES[int(bits, 2)]


def oam_to_bits(charge: int) -> str:
    """Map an OAM charge back to 2 bits."""
    return format(OAM_STATES.index(charge), f"0{BITS_PER_SYMBOL}b")


def modulate_oam_symbol(modulator: WaveModulator, charge: int) -> tuple[np.ndarray, np.ndarray]:
    """Modulate one symbol (OAM charge) onto a wave structure; return (Ex, Ey)."""
    # symbol_index == charge because OAM_STATES are [0,1,2,3] in order
    mod_result = modulator.modulate_bits("00", symbol_index=charge)
    field = mod_result.event.field
    Ex = field.Ex[0, :, :, field.shape[3] // 2].copy()
    Ey = field.Ey[0, :, :, field.shape[3] // 2].copy()
    return Ex, Ey


def propagate_channel(
    Ex: np.ndarray,
    Ey: np.ndarray,
    cn2: float,
    turb_model: TurbulenceModel,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate both polarization components through the turbulence channel."""
    Erx = turb_model.propagate(Ex, GRID_X, GRID_Y)
    Erxy = turb_model.propagate(Ey, GRID_X, GRID_Y)
    return Erx, Erxy


def measure_oam(Ex: np.ndarray, Ey: np.ndarray) -> int:
    """Measure the OAM charge of the received field via WaveAnalyzer.

    Builds a WaveEvent from the received field, analyzes it, and rounds the
    measured oam_per_photon to the nearest transmitted OAM state.
    """
    rx_field = WaveField(
        Ex=Ex[None, :, :, None],
        Ey=Ey[None, :, :, None],
        x=GRID_X,
        y=GRID_Y,
        z=np.array([0.0]),
        t=np.array([0.0]),
    )
    rx_event = WaveEvent.create({"channel_cn2": None}, rx_field)
    from xpock.analysis import WaveAnalyzer

    props = WaveAnalyzer().analyze(rx_event)
    measured = props.oam_per_photon if props.oam_per_photon is not None else 0.0
    # Round to nearest transmitted charge
    return min(OAM_STATES, key=lambda c: abs(c - measured))


def run_link(
    payload_bytes: bytes,
    cn2: float,
    n_screens: int = N_SCREENS,
    seed: int = SEED,
    verbose: bool = True,
) -> dict[str, Any]:
    """Transmit payload_bytes over the wave-structure OAM link at turbulence Cn^2=cn2."""
    turb_cfg = TurbulenceConfig(
        wavelength=WAVELENGTH,
        distance=DISTANCE_M,
        cn2=cn2,
        n_screens=n_screens,
        seed=seed,
    )
    turb = TurbulenceModel(turb_cfg)

    scheme = ModulationScheme()
    scheme.add_dimension(ModulationDimension.OAM_CHARGE, OAM_STATES)
    modulator = WaveModulator(scheme=scheme, grid_arrays=GRID)

    bit_string = "".join(f"{b:08b}" for b in payload_bytes)
    pad = (-len(bit_string)) % BITS_PER_SYMBOL
    bit_string += "0" * pad

    n_symbols = len(bit_string) // BITS_PER_SYMBOL
    n_bits_payload = len(payload_bytes) * 8

    bit_errors = 0
    symbol_errors = 0
    per_symbol: list[dict[str, Any]] = []

    for i in range(n_symbols):
        sym_bits = bit_string[i * BITS_PER_SYMBOL : (i + 1) * BITS_PER_SYMBOL]
        tx_charge = bits_to_oam(sym_bits)

        # Transmit
        Ex, Ey = modulate_oam_symbol(modulator, tx_charge)

        # Channel
        Erx, Erxy = propagate_channel(Ex, Ey, cn2, turb)

        # Receive + demodulate
        rx_charge = measure_oam(Erx, Erxy)

        rx_bits = oam_to_bits(rx_charge)
        sym_bit_errors = sum(b != r for b, r in zip(sym_bits, rx_bits))
        sym_error = int(sym_bit_errors > 0)
        bit_errors += sym_bit_errors
        symbol_errors += sym_error

        per_symbol.append(
            {
                "symbol": i,
                "tx_charge": tx_charge,
                "tx_bits": sym_bits,
                "rx_charge": rx_charge,
                "rx_bits": rx_bits,
                "bit_errors": sym_bit_errors,
                "symbol_error": sym_error,
            }
        )

    total_bits = n_symbols * BITS_PER_SYMBOL
    ber = bit_errors / total_bits if total_bits else 0.0
    ser = symbol_errors / n_symbols if n_symbols else 0.0

    recovered_bits = "".join(oam_to_bits(s["rx_charge"]) for s in per_symbol)
    recovered_bits = recovered_bits[:n_bits_payload]
    original_bits = bit_string[:n_bits_payload]
    payload_exact = recovered_bits == original_bits

    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "wavelength_m": WAVELENGTH,
        "distance_m": DISTANCE_M,
        "cn2": cn2,
        "n_screens": n_screens,
        "seed": seed,
        "bits_per_symbol": BITS_PER_SYMBOL,
        "n_symbols": n_symbols,
        "payload_bytes": len(payload_bytes),
        "payload_bits": n_bits_payload,
        "total_bits_transmitted": total_bits,
        "bit_errors": bit_errors,
        "symbol_errors": symbol_errors,
        "ber": ber,
        "ser": ser,
        "payload_recovered_bit_exact": payload_exact,
        "per_symbol": per_symbol,
    }

    if verbose:
        print(
            f"  Cn^2={cn2:.0e}  symbols={n_symbols}  "
            f"BER={ber:.4f} ({bit_errors}/{total_bits})  "
            f"SER={ser:.4f} ({symbol_errors}/{n_symbols})  "
            f"payload_exact={payload_exact}"
        )

    return result


def main() -> int:
    out = Path("./xpock_output")
    out.mkdir(parents=True, exist_ok=True)

    # Real payload the receiver does NOT possess
    payload = b"XPOCK-HX241-CELL-TOWER-SUBSTITUTE"

    print("=" * 70)
    print("XPOCK — HX-241 Cell-Tower-Substitute Information Link")
    print("=" * 70)
    print(f"Payload ({len(payload)} bytes): {payload!r}")
    print(f"Information carrier: OAM charge {OAM_STATES} ({BITS_PER_SYMBOL} bits/symbol)")
    print(f"Link: {DISTANCE_M} m, {WAVELENGTH*1e9:.0f} nm, {N_SCREENS} turbulence screens")
    print()

    results: list[dict[str, Any]] = []
    for cn2 in [0.0, 1e-14, 1e-13, 1e-12]:
        r = run_link(payload, cn2, verbose=True)
        results.append(r)

    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Cn^2':>10} {'BER':>10} {'SER':>10} {'bit_errors':>12} {'payload_exact':>15}")
    print("-" * 70)
    for r in results:
        print(
            f"{r['cn2']:.0e}  {r['ber']:.6f}  {r['ser']:.6f}  "
            f"{r['bit_errors']:>10}  {str(r['payload_recovered_bit_exact']):>15}"
        )

    results_path = out / "hx241_cell_tower_link_results.json"
    with open(results_path, "w") as f:
        json.dump(
            {
                "payload": payload.decode("ascii", errors="replace"),
                "link": {
                    "wavelength_m": WAVELENGTH,
                    "distance_m": DISTANCE_M,
                    "n_screens": N_SCREENS,
                    "seed": SEED,
                    "bits_per_symbol": BITS_PER_SYMBOL,
                    "oam_states": OAM_STATES,
                },
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\nResults saved to: {results_path}")

    # Contract: clean channel MUST recover bit-exactly
    assert results[0]["payload_recovered_bit_exact"] is True, (
        "clean channel failed to recover payload bit-exactly"
    )
    assert results[0]["ber"] == 0.0 and results[0]["ser"] == 0.0, (
        "clean channel BER/SER must be 0"
    )

    print("\nEnd-to-end information transmission verified on clean channel.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
