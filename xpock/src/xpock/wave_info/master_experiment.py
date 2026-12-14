"""Reproducible master experiment for structured-light communication.

This experiment screens 648 SKM source configurations, then evaluates the
shortlist against OAM, intensity modulation, and 4-PPM using paired channel
realizations, equal average launched photon budgets, photon-counting receiver
models, independent screening/validation seeds, and confidence intervals.

The implementation uses XPOCK's SpatialMode and PolarizationTexture generators
and TurbulenceModel propagation. All outputs are simulations, not hardware
measurements or evidence that a proposed link has been physically demonstrated.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import csv
import itertools
import json
import math
from pathlib import Path
import platform
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from xpock.core import PolarizationState
from xpock.properties import (
    PolarizationConfig,
    PolarizationTexture,
    SpatialMode,
    SpatialModeConfig,
    TopologicalCharge,
    TopologicalChargeConfig,
)
from xpock.wave_info.turbulence import TurbulenceConfig, TurbulenceModel


@dataclass(frozen=True)
class CandidateSpec:
    """One pre-registered SKM source configuration."""
    spatial_mode: str
    phase_front: str
    apodization: str
    coherence: str
    polarization_rotation_rad: float
    topology_radius_factor: float = 1.0

    @property
    def candidate_id(self) -> str:
        angle = f"{self.polarization_rotation_rad:.4f}".replace(".", "p")
        radius = f"{self.topology_radius_factor:.2f}".replace(".", "p")
        return "__".join((self.spatial_mode, self.phase_front, self.apodization,
                          self.coherence, f"pol{angle}", f"radius{radius}"))


@dataclass
class MasterExperimentConfig:
    """Physical, numerical, and statistical settings.

    Lengths are SI units. ``photons_per_symbol`` is the mean number of photons
    launched per data symbol before receiver-aperture and optical losses.
    Three SKM analyzer bases share that budget equally; they do not each get a
    full copy of the photon budget.
    """
    grid_size: int = 96
    grid_extent_m: float = 0.05
    wavelength_m: float = 1.55e-6
    beam_waist_m: float = 0.012
    skyrmion_radius_m: float = 0.008
    receiver_aperture_radius_m: float = 0.020
    optical_efficiency: float = 0.70
    distance_m: float = 100.0
    n_screens: int = 3
    inner_scale_m: float = 5.0e-3
    outer_scale_m: float = 10.0
    amplitude_turbulence: bool = True
    validation_amplitude_turbulence_modes: Tuple[bool, ...] = (False, True)
    amplitude_scale: float = 0.189
    screening_cn2: float = 1.0e-13
    screening_photons: float = 1.0e5
    screening_trials_per_state: int = 8
    validation_cn2_values: Tuple[float, ...] = (0.0, 1.0e-14, 1.0e-12, 1.0e-11)
    validation_distances_m: Tuple[float, ...] = (100.0, 500.0)
    photons_per_symbol: Tuple[float, ...] = (1.0e3, 1.0e4, 1.0e5, 1.0e6)
    photon_budget_convention: str = "equal_divide"
    validation_trials_per_state: int = 15
    confirmation_trials_per_state: int = 30
    top_k: int = 3
    candidate_limit: Optional[int] = None
    constellation: Tuple[int, ...] = (-2, -1, 1, 2)
    coherence_realizations: int = 6
    coherence_short_factor: float = 0.25
    coherence_long_factor: float = 0.75
    dark_counts_per_polarimeter_pixel: float = 0.01
    dark_counts_per_scalar_channel: float = 0.01
    read_noise_electrons: float = 1.0
    minimum_pixel_counts: float = 2.0
    minimum_valid_pixel_fraction: float = 0.85
    ppm_jitter_sigma_slots: float = 0.06
    intensity_pilot_fraction: float = 0.10
    grid_convergence_sizes: Tuple[int, ...] = (48, 64, 96, 128)
    seed: int = 20261213
    output_dir: str = "xpock_output/master_experiment"

    def validate(self) -> None:
        integer_fields = {
            "grid_size": self.grid_size,
            "n_screens": self.n_screens,
            "screening_trials_per_state": self.screening_trials_per_state,
            "validation_trials_per_state": self.validation_trials_per_state,
            "confirmation_trials_per_state": self.confirmation_trials_per_state,
            "top_k": self.top_k,
            "coherence_realizations": self.coherence_realizations,
            "seed": self.seed,
        }
        if any(not isinstance(value, (int, np.integer)) for value in integer_fields.values()):
            raise ValueError("grid, screen, trial, shortlist, coherence and seed settings must be integers")
        if self.candidate_limit is not None and not isinstance(self.candidate_limit, (int, np.integer)):
            raise ValueError("candidate_limit must be an integer when set")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.grid_size < 32:
            raise ValueError("grid_size must be >= 32")
        if self.grid_size % 2:
            raise ValueError("grid_size must be even for the FFT grids used here")
        if (self.n_screens < 1 or self.screening_trials_per_state < 1
                or self.validation_trials_per_state < 1 or self.confirmation_trials_per_state < 1):
            raise ValueError("screen count and all stage trial counts must be positive")
        if self.top_k < 1:
            raise ValueError("top_k must be positive")
        if self.candidate_limit is not None and self.candidate_limit < 1:
            raise ValueError("candidate_limit must be positive when set")
        if (len(self.constellation) < 2
                or any(not isinstance(q, (int, np.integer)) for q in self.constellation)
                or len(set(self.constellation)) != len(self.constellation)
                or (len(self.constellation) & (len(self.constellation) - 1)) != 0):
            raise ValueError("constellation must contain a power-of-two number of unique integer charges")
        if not (0.0 < self.optical_efficiency <= 1.0):
            raise ValueError("optical_efficiency must be in (0, 1]")
        if not (0.0 <= self.intensity_pilot_fraction < 1.0):
            raise ValueError("intensity_pilot_fraction must be in [0, 1)")
        geometry = (self.grid_extent_m, self.beam_waist_m, self.skyrmion_radius_m,
                    self.receiver_aperture_radius_m, self.wavelength_m,
                    self.inner_scale_m, self.outer_scale_m)
        if any(not math.isfinite(v) or v <= 0 for v in geometry):
            raise ValueError("wavelength, geometry and turbulence scales must be finite and positive")
        if self.receiver_aperture_radius_m >= self.grid_extent_m / 2:
            raise ValueError("receiver aperture must fit inside the computational grid")
        if not self.photons_per_symbol or any((not math.isfinite(p)) or p <= 0 for p in self.photons_per_symbol):
            raise ValueError("photon budgets must be non-empty, finite and positive")
        if self.photon_budget_convention not in ("equal_divide", "skm_3x"):
            raise ValueError("photon_budget_convention must be 'equal_divide' or 'skm_3x'")
        if not math.isfinite(self.screening_photons) or self.screening_photons <= 0:
            raise ValueError("screening_photons must be finite and positive")
        detector_values = (self.dark_counts_per_polarimeter_pixel,
                           self.dark_counts_per_scalar_channel,
                           self.read_noise_electrons, self.minimum_pixel_counts,
                           self.minimum_valid_pixel_fraction, self.ppm_jitter_sigma_slots)
        if any((not math.isfinite(v)) or v < 0 for v in detector_values):
            raise ValueError("detector noise, thresholds and timing jitter must be finite and non-negative")
        if not (0.0 < self.minimum_valid_pixel_fraction <= 1.0):
            raise ValueError("minimum_valid_pixel_fraction must be in (0, 1]")
        if self.coherence_realizations < 1:
            raise ValueError("coherence_realizations must be positive")
        if (not self.validation_cn2_values
                or any((not math.isfinite(c)) or c < 0 for c in self.validation_cn2_values)
                or not math.isfinite(self.screening_cn2) or self.screening_cn2 < 0):
            raise ValueError("Cn2 values must be non-empty, finite and non-negative")
        if not self.validation_distances_m or any((not math.isfinite(d)) or d <= 0 for d in self.validation_distances_m):
            raise ValueError("validation distances must be non-empty, finite and positive")
        if not self.validation_amplitude_turbulence_modes or any(
                not isinstance(v, (bool, np.bool_)) for v in self.validation_amplitude_turbulence_modes):
            raise ValueError("validation_amplitude_turbulence_modes must contain booleans")
        if not self.grid_convergence_sizes or any(
                not isinstance(n, (int, np.integer)) or n < 16 or n % 2
                for n in self.grid_convergence_sizes):
            raise ValueError("grid_convergence_sizes must contain even integer grid sizes >= 16")
        if (not math.isfinite(self.amplitude_scale) or self.amplitude_scale < 0
                or not math.isfinite(self.coherence_short_factor) or self.coherence_short_factor <= 0
                or not math.isfinite(self.coherence_long_factor) or self.coherence_long_factor <= 0):
            raise ValueError("amplitude scale and coherence-length factors must be finite and valid")



def _seeded_rng(master_seed: int, *stream: int) -> np.random.Generator:
    """Create a deterministic independent RNG stream using SeedSequence."""
    return np.random.default_rng(np.random.SeedSequence([int(master_seed), *map(int, stream)]))


def _derived_seed(master_seed: int, *stream: int) -> int:
    """Derive a uint32 seed for third-party nodes that accept integer seeds."""
    sequence = np.random.SeedSequence([int(master_seed), *map(int, stream)])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def generate_candidate_space() -> List[CandidateSpec]:
    """Return the expanded candidate screening space.

    Spatial modes reuse XPOCK's ``SpatialMode`` generator: gaussian,
    hermite_gaussian, laguerre_gaussian, super_gaussian and bessel. The
    bessel envelope is non-diffracting and is included to test whether a
    turbulence-resistant spatial profile improves any scheme. The skyrmion
    texture radius is extended to smaller (0.5x) and larger (1.5x) values to
    probe the trade-off between texture confinement (measurement resolution)
    and spatial extent (turbulence averaging).

    Returns 5 × 3 × 2 × 3 × 3 × 5 = 1350 candidate configurations. Every
    configuration carries the same two bits per symbol via the constellation
    ``(-2, -1, +1, +2)``.
    """
    specs = [CandidateSpec(*values) for values in itertools.product(
        ("gaussian", "hermite_gaussian", "laguerre_gaussian", "super_gaussian", "bessel"),
        ("flat", "tilt_x", "defocus"),
        ("none", "raised_cosine"),
        ("coherent", "gs_short", "gs_long"),
        (0.0, math.pi / 8.0, math.pi / 4.0),
        (0.5, 0.75, 1.0, 1.25, 1.5),
    )]
    return specs


def wilson_interval(errors: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Two-sided 95% Wilson score interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 1.0)
    p = errors / total
    den = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / den
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / den
    return (max(0.0, center - half), min(1.0, center + half))


def mutual_information_from_confusion(confusion: np.ndarray) -> float:
    """Empirical I(X;Y), with the last output column reserved for erasures."""
    c = np.asarray(confusion, dtype=np.float64)
    total = float(c.sum())
    if total <= 0:
        return 0.0
    pxy = c / total
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    denom = px @ py
    nz = pxy > 0
    return float(np.sum(pxy[nz] * np.log2(pxy[nz] / denom[nz])))



def mutual_information_bootstrap_interval(confusion: np.ndarray, seed: int = 0,
                                          n_boot: int = 300) -> Tuple[float, float]:
    """Parametric bootstrap percentile interval for empirical mutual information."""
    c = np.asarray(confusion, dtype=np.int64)
    total = int(c.sum())
    if total <= 0 or n_boot <= 0:
        return (0.0, 0.0)
    probabilities = c.ravel().astype(np.float64) / total
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_boot, dtype=np.float64)
    # Preserve the pre-registered input prior: the experiment transmits a
    # balanced number of each symbol, so bootstrap conditional output counts
    # within each transmitted-symbol row rather than resampling the input mix.
    conditional = np.zeros_like(c, dtype=np.float64)
    row_totals = c.sum(axis=1)
    for row, n_row in enumerate(row_totals):
        if n_row > 0:
            conditional[row] = c[row] / n_row
    for i in range(n_boot):
        draw = np.zeros_like(c)
        for row, n_row in enumerate(row_totals):
            if n_row > 0:
                draw[row] = rng.multinomial(int(n_row), conditional[row])
        estimates[i] = mutual_information_from_confusion(draw)
    lo, hi = np.quantile(estimates, (0.025, 0.975))
    return float(lo), float(hi)

def analyzer_intensities(ex: np.ndarray, ey: np.ndarray) -> Tuple[np.ndarray, ...]:
    """Ideal H,V,D,A,R,L analyzer outputs, consistent with XPOCK Stokes signs."""
    h = np.abs(ex) ** 2
    v = np.abs(ey) ** 2
    d = 0.5 * np.abs(ex + ey) ** 2
    a = 0.5 * np.abs(ex - ey) ** 2
    # XPOCK defines S3 = 2 Im(Ex conj(Ey)) / S0.
    r = 0.5 * np.abs(ex + 1j * ey) ** 2
    l = 0.5 * np.abs(ex - 1j * ey) ** 2
    return h, v, d, a, r, l


def stokes_from_counts(counts: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Reconstruct normalized Stokes components and estimated vector length."""
    h, v, d, a, r, l = [np.asarray(c, dtype=np.float64) for c in counts]
    s1 = (h - v) / np.maximum(h + v, 1e-12)
    s2 = (d - a) / np.maximum(d + a, 1e-12)
    s3 = (r - l) / np.maximum(r + l, 1e-12)
    vec = np.stack((s1, s2, s3), axis=0)
    length = np.linalg.norm(vec, axis=0)
    unit = vec / np.maximum(length, 1e-12)[None, :, :]
    return unit, length


def solid_angle_charge(n: np.ndarray, domain_mask: Optional[np.ndarray] = None) -> float:
    """Lattice solid-angle estimate of the skyrmion number from unit Stokes vectors."""
    n = np.asarray(n, dtype=np.float64)
    if n.ndim != 3 or n.shape[0] != 3:
        raise ValueError("n must have shape (3, ny, nx)")
    n00, n01 = n[:, :-1, :-1], n[:, :-1, 1:]
    n11, n10 = n[:, 1:, 1:], n[:, 1:, :-1]

    def omega(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        numerator = np.sum(a * np.cross(b, c, axis=0), axis=0)
        denominator = (1.0 + np.sum(a * b, axis=0) + np.sum(b * c, axis=0)
                       + np.sum(c * a, axis=0))
        return 2.0 * np.arctan2(numerator, denominator)

    values = omega(n00, n11, n01) + omega(n00, n10, n11)
    if domain_mask is not None:
        mask = np.asarray(domain_mask, dtype=bool)
        plaquette_mask = (mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, 1:] & mask[1:, :-1])
        values = np.where(plaquette_mask, values, 0.0)
    return float(np.sum(values) / (4.0 * np.pi))


def _make_grid(size: int, extent: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    x = np.linspace(-extent / 2.0, extent / 2.0, size, dtype=np.float64)
    y = x.copy()
    X, Y = np.meshgrid(x, y, indexing="xy")
    dx = float(x[1] - x[0])
    return x, y, X, Y, dx


def _power(field: np.ndarray, dx: float) -> float:
    return float(np.sum(np.abs(field) ** 2) * dx * dx)


def _normalize_scalar(field: np.ndarray, dx: float) -> np.ndarray:
    p = _power(field, dx)
    if p <= 0.0:
        raise ValueError("cannot normalize a zero-power field")
    return field / math.sqrt(p)


def _normalize_jones(ex: np.ndarray, ey: np.ndarray, dx: float) -> Tuple[np.ndarray, np.ndarray]:
    p = _power(ex, dx) + _power(ey, dx)
    if p <= 0.0:
        raise ValueError("cannot normalize a zero-power Jones field")
    scale = 1.0 / math.sqrt(p)
    return ex * scale, ey * scale


def _candidate_envelope(spec: CandidateSpec, cfg: MasterExperimentConfig,
                        X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    mode_cfg = SpatialModeConfig(
        mode=spec.spatial_mode,
        n=1 if spec.spatial_mode == "hermite_gaussian" else 0,
        m=0,
        p=0,
        l=1 if spec.spatial_mode == "laguerre_gaussian" else 0,
        waist=cfg.beam_waist_m,
        wavelength=cfg.wavelength_m,
    )
    envelope = SpatialMode(mode_cfg).evaluate(X, Y, z=0.0)
    radius = np.sqrt(X * X + Y * Y)
    if spec.apodization == "raised_cosine":
        edge = cfg.grid_extent_m * 0.42
        start = edge * 0.78
        taper = np.ones_like(radius)
        band = (radius > start) & (radius < edge)
        taper[band] = 0.5 * (1.0 + np.cos(np.pi * (radius[band] - start) / (edge - start)))
        taper[radius >= edge] = 0.0
        envelope = envelope * taper
    if spec.phase_front == "tilt_x":
        envelope = envelope * np.exp(1j * (2.0 * np.pi / cfg.grid_extent_m) * 0.25 * X)
    elif spec.phase_front == "defocus":
        envelope = envelope * np.exp(1j * 0.25 * (radius / cfg.beam_waist_m) ** 2)
    return envelope.astype(np.complex128)


def _gaussian_schell_scalar(envelope: np.ndarray, dx: float, coherence_length: float,
                            rng: np.random.Generator) -> np.ndarray:
    """One complex-Gaussian realization of a Gaussian-Schell spatial source.

    A Gaussian spectral filter gives a Gaussian spatial mutual-coherence
    kernel. Each realization is normalized to the same launch energy; detector
    intensities, not complex fields, are averaged across realizations.
    """
    ny, nx = envelope.shape
    fx = np.fft.fftfreq(nx, d=dx)
    fy = np.fft.fftfreq(ny, d=dx)
    FX, FY = np.meshgrid(fx, fy, indexing="xy")
    k2 = (2.0 * np.pi * FX) ** 2 + (2.0 * np.pi * FY) ** 2
    spectral_amplitude = np.exp(-0.25 * coherence_length * coherence_length * k2)
    white = (rng.standard_normal((ny, nx)) + 1j * rng.standard_normal((ny, nx))) / math.sqrt(2.0)
    noise = np.fft.ifft2(np.fft.fft2(white) * spectral_amplitude)
    rms = math.sqrt(float(np.mean(np.abs(noise) ** 2)))
    if rms <= 1e-15:
        raise RuntimeError("Gaussian-Schell realization collapsed numerically")
    return envelope * (noise / rms)


def _make_skm_source(spec: CandidateSpec, charge: int, cfg: MasterExperimentConfig,
                     X: np.ndarray, Y: np.ndarray, dx: float,
                     rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    envelope = _candidate_envelope(spec, cfg, X, Y)
    if spec.coherence in ("gs_short", "gs_long"):
        factor = cfg.coherence_short_factor if spec.coherence == "gs_short" else cfg.coherence_long_factor
        envelope = _gaussian_schell_scalar(
            envelope, dx, factor * cfg.beam_waist_m, rng
        )
    pol = PolarizationTexture(PolarizationConfig(
        state=PolarizationState.SKYRMIONIC,
        skyrmion_radius=cfg.skyrmion_radius_m * spec.topology_radius_factor,
        skyrmion_charge=int(charge),
    ))
    ex, ey = pol.evaluate(X, Y)
    ex, ey = ex * envelope, ey * envelope
    angle = spec.polarization_rotation_rad
    c, s = math.cos(angle), math.sin(angle)
    ex, ey = c * ex - s * ey, s * ex + c * ey
    return _normalize_jones(ex, ey, dx)


def _make_turbulence(cfg: MasterExperimentConfig, distance: float, cn2: float,
                     seed: int, amplitude_turbulence: Optional[bool] = None) -> TurbulenceModel:
    use_amplitude = cfg.amplitude_turbulence if amplitude_turbulence is None else amplitude_turbulence
    return TurbulenceModel(TurbulenceConfig(
        wavelength=cfg.wavelength_m,
        distance=distance,
        cn2=cn2,
        inner_scale=cfg.inner_scale_m,
        outer_scale=cfg.outer_scale_m,
        n_screens=cfg.n_screens,
        seed=seed,
        amplitude_turbulence=use_amplitude,
        amplitude_scale=cfg.amplitude_scale,
    ))


def _draw_screen_bank(model: TurbulenceModel, shape: Tuple[int, int], dx: float,
                      distance: float, n_screens: int) -> Tuple[List[np.ndarray], Optional[List[np.ndarray]]]:
    dz = distance / n_screens
    phase = [model.generate_phase_screen(shape, dx, dz) for _ in range(n_screens)]
    amplitude = None
    if model.cfg.amplitude_turbulence:
        amplitude = [model.generate_amplitude_screen(shape, dx, dz) for _ in range(n_screens)]
    return phase, amplitude


def _propagate(model: TurbulenceModel, field: np.ndarray, x: np.ndarray, y: np.ndarray,
               screens: Tuple[List[np.ndarray], Optional[List[np.ndarray]]]) -> np.ndarray:
    return model.propagate(field, x, y, phase_screens=screens[0], amplitude_screens=screens[1])


def _aperture_mask(X: np.ndarray, Y: np.ndarray, cfg: MasterExperimentConfig) -> np.ndarray:
    return (X * X + Y * Y) <= cfg.receiver_aperture_radius_m ** 2


def _sample_analyzer_counts(projections: Sequence[np.ndarray], photons_rx: float,
                            texture_mask: np.ndarray, cfg: MasterExperimentConfig,
                            rng: np.random.Generator) -> Tuple[float, float]:
    """Photon-counting Stokes receiver; total photons are split over 3 bases."""
    h, v, d, a, r, l = [np.asarray(p, dtype=np.float64) for p in projections]
    pairs = ((h, v), (d, a), (r, l))
    sampled: List[np.ndarray] = []
    for plus, minus in pairs:
        total = float(np.sum(plus + minus))
        if total <= 0.0 or photons_rx <= 0.0:
            sampled.extend((np.zeros_like(plus), np.zeros_like(minus)))
            continue
        # Each analyzer basis receives one-third of the complete photon budget.
        mu_plus = (photons_rx / 3.0) * plus / total
        mu_minus = (photons_rx / 3.0) * minus / total
        dark = cfg.dark_counts_per_polarimeter_pixel
        c_plus = rng.poisson(mu_plus + dark).astype(np.float64)
        c_minus = rng.poisson(mu_minus + dark).astype(np.float64)
        if cfg.read_noise_electrons > 0.0:
            c_plus += rng.normal(0.0, cfg.read_noise_electrons, c_plus.shape)
            c_minus += rng.normal(0.0, cfg.read_noise_electrons, c_minus.shape)
        sampled.extend((np.maximum(c_plus - dark, 0.0), np.maximum(c_minus - dark, 0.0)))
    unit, dop_estimate = stokes_from_counts(sampled)
    pixel_counts = sum(sampled)
    valid = (pixel_counts >= cfg.minimum_pixel_counts) & (dop_estimate >= 0.5)
    valid_fraction = float(np.mean(valid[texture_mask]))
    q = solid_angle_charge(unit, texture_mask & valid)
    return q, valid_fraction


@dataclass
class _Accumulator:
    constellation: Tuple[int, ...]
    confusion: np.ndarray = field(init=False)
    bit_errors: int = 0
    symbol_errors: int = 0
    erasures: int = 0
    trials: int = 0
    q_values: List[float] = field(default_factory=list)
    valid_fractions: List[float] = field(default_factory=list)
    received_photons: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.confusion = np.zeros((len(self.constellation), len(self.constellation) + 1), dtype=np.int64)

    def add(self, tx_index: int, rx_index: Optional[int], *, q: Optional[float] = None,
            valid_fraction: Optional[float] = None, photons_rx: Optional[float] = None) -> None:
        m = len(self.constellation)
        col = m if rx_index is None else int(rx_index)
        self.confusion[tx_index, col] += 1
        self.trials += 1
        if rx_index is None:
            self.erasures += 1
            self.bit_errors += int(math.ceil(math.log2(m)))
            self.symbol_errors += 1
        else:
            bits_tx = tx_index
            bits_rx = int(rx_index)
            nbits = int(math.ceil(math.log2(m)))
            nerr = bin(bits_tx ^ bits_rx).count("1")
            self.bit_errors += nerr
            self.symbol_errors += int(nerr > 0)
        if q is not None and math.isfinite(q):
            self.q_values.append(float(q))
        if valid_fraction is not None:
            self.valid_fractions.append(float(valid_fraction))
        if photons_rx is not None:
            self.received_photons.append(float(photons_rx))

    def summary(self, scheme: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        nbits = int(math.ceil(math.log2(len(self.constellation))))
        ser = self.symbol_errors / self.trials if self.trials else 1.0
        ber = self.bit_errors / (self.trials * nbits) if self.trials else 1.0
        ser_ci = wilson_interval(self.symbol_errors, self.trials)
        ber_ci = wilson_interval(self.bit_errors, self.trials * nbits)
        return {
            "scheme": scheme,
            "trials": self.trials,
            "symbol_errors": self.symbol_errors,
            "bit_errors": self.bit_errors,
            "erasures": self.erasures,
            "ser": ser,
            "ser_ci95": list(ser_ci),
            "ber": ber,
            "ber_ci95": list(ber_ci),
            "mutual_information_bits_per_symbol": mutual_information_from_confusion(self.confusion),
            "mutual_information_ci95": list(mutual_information_bootstrap_interval(
                self.confusion, seed=self.trials + self.bit_errors + 17
            )),
            "confusion_matrix": self.confusion.tolist(),
            "mean_q": float(np.mean(self.q_values)) if self.q_values else None,
            "std_q": float(np.std(self.q_values)) if self.q_values else None,
            "mean_valid_pixel_fraction": float(np.mean(self.valid_fractions)) if self.valid_fractions else None,
            "mean_received_photons": float(np.mean(self.received_photons)) if self.received_photons else None,
            "metadata": metadata or {},
        }


def _skm_symbol(spec: CandidateSpec, tx_index: int, cfg: MasterExperimentConfig,
                model: TurbulenceModel, screens: Tuple[List[np.ndarray], Optional[List[np.ndarray]]],
                x: np.ndarray, y: np.ndarray, X: np.ndarray, Y: np.ndarray, dx: float,
                aperture: np.ndarray, rng: np.random.Generator, photons: float
                ) -> Tuple[Optional[int], float, float, float]:
    charge = cfg.constellation[tx_index]
    n_real = cfg.coherence_realizations if spec.coherence != "coherent" else 1
    projection_sum = [np.zeros_like(X, dtype=np.float64) for _ in range(6)]
    captured = 0.0
    for _ in range(n_real):
        ex, ey = _make_skm_source(spec, charge, cfg, X, Y, dx, rng)
        ex_rx = _propagate(model, ex, x, y, screens)
        ey_rx = _propagate(model, ey, x, y, screens)
        ex_rx = np.where(aperture, ex_rx, 0.0)
        ey_rx = np.where(aperture, ey_rx, 0.0)
        captured += _power(ex_rx, dx) + _power(ey_rx, dx)
        for i, image in enumerate(analyzer_intensities(ex_rx, ey_rx)):
            projection_sum[i] += image
    captured /= n_real
    projection_mean = [p / n_real for p in projection_sum]
    # Photon-budget fairness: under "equal_divide" (default) SKM splits its
    # total launch budget equally across the 3 analyzer bases (each gets
    # photons/3), while scalar baselines spend the full budget on one
    # measurement — penalising SKM in photon-starved regimes. Under "skm_3x"
    # SKM receives 3x the budget so each basis gets the same photons as a
    # scalar channel; this isolates whether SKM's receiver structure or the
    # photon split is responsible for any performance gap.
    budget_multiplier = 3.0 if cfg.photon_budget_convention == "skm_3x" else 1.0
    photons_rx = photons * cfg.optical_efficiency * captured * budget_multiplier
    texture_radius = cfg.skyrmion_radius_m * spec.topology_radius_factor
    texture_mask = (X * X + Y * Y) <= (texture_radius + 1.5 * dx) ** 2
    q, valid_fraction = _sample_analyzer_counts(projection_mean, photons_rx, texture_mask, cfg, rng)
    if valid_fraction < cfg.minimum_valid_pixel_fraction:
        return None, q, valid_fraction, photons_rx
    rx_index = int(np.argmin([abs(q - charge_value) for charge_value in cfg.constellation]))
    return rx_index, q, valid_fraction, photons_rx


def _gram_schmidt(fields: Sequence[np.ndarray], dx: float) -> List[np.ndarray]:
    basis: List[np.ndarray] = []
    for raw in fields:
        v = np.asarray(raw, dtype=np.complex128).copy()
        for u in basis:
            v -= np.sum(np.conj(u) * v) * dx * dx * u
        norm = math.sqrt(max(_power(v, dx), 0.0))
        if norm > 1e-12:
            basis.append(v / norm)
    if len(basis) != len(fields):
        raise ValueError("OAM states are linearly dependent on this grid/aperture")
    return basis


def _make_oam_basis(cfg: MasterExperimentConfig, spec: Optional[CandidateSpec],
                    X: np.ndarray, Y: np.ndarray, dx: float
                    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Create either candidate-matched azimuthal modes or canonical LG OAM.

    ``spec=None`` selects the independent canonical Laguerre-Gaussian OAM
    reference. A CandidateSpec selects a matched-profile OAM control whose
    envelope/phase/apodization is shared with the corresponding SKM candidate.
    """
    fields: List[np.ndarray] = []
    if spec is None:
        for charge in cfg.constellation:
            mode = SpatialMode(SpatialModeConfig(
                mode="laguerre_gaussian", p=0, l=int(charge),
                waist=cfg.beam_waist_m, wavelength=cfg.wavelength_m,
            )).evaluate(X, Y, z=0.0)
            fields.append(_normalize_scalar(mode, dx))
    else:
        base = _candidate_envelope(spec, cfg, X, Y)
        radius = np.sqrt(X * X + Y * Y)
        phi = np.arctan2(Y, X)
        for charge in cfg.constellation:
            vortex = (radius / cfg.beam_waist_m) ** abs(int(charge)) * np.exp(1j * int(charge) * phi)
            fields.append(_normalize_scalar(base * vortex, dx))
    tx_basis = _gram_schmidt(fields, dx)
    aperture = _aperture_mask(X, Y, cfg)
    rx_fields = [np.where(aperture, f, 0.0) for f in tx_basis]
    rx_basis = _gram_schmidt(rx_fields, dx)
    return tx_basis, rx_basis


def _scalar_source(spec: CandidateSpec, cfg: MasterExperimentConfig,
                   X: np.ndarray, Y: np.ndarray, dx: float,
                   rng: np.random.Generator) -> np.ndarray:
    """Generate a unit-energy scalar source with the candidate's envelope/coherence."""
    envelope = _candidate_envelope(spec, cfg, X, Y)
    if spec.coherence in ("gs_short", "gs_long"):
        factor = cfg.coherence_short_factor if spec.coherence == "gs_short" else cfg.coherence_long_factor
        envelope = _gaussian_schell_scalar(envelope, dx, factor * cfg.beam_waist_m, rng)
    return _normalize_scalar(envelope, dx)


def _oam_symbol(tx_index: int, spec: Optional[CandidateSpec], cfg: MasterExperimentConfig,
                model: TurbulenceModel,
                screens: Tuple[List[np.ndarray], Optional[List[np.ndarray]]],
                tx_basis: Sequence[np.ndarray], rx_basis: Sequence[np.ndarray],
                x: np.ndarray, y: np.ndarray, X: np.ndarray, Y: np.ndarray,
                dx: float, aperture: np.ndarray, rng: np.random.Generator,
                photons: float) -> Tuple[Optional[int], float]:
    """Matched-envelope OAM link with coherent or Gaussian-Schell illumination."""
    n_real = (cfg.coherence_realizations
              if spec is not None and spec.coherence != "coherent" else 1)
    mode_power = np.zeros(len(rx_basis), dtype=np.float64)
    captured = 0.0
    # Canonical LG OAM is a fully coherent reference. Candidate-matched OAM
    # can additionally inherit that candidate's spatial coherence model.
    for _ in range(n_real):
        if spec is None or spec.coherence == "coherent":
            ex_tx = tx_basis[tx_index]
        else:
            scalar = _scalar_source(spec, cfg, X, Y, dx, rng)
            q = int(cfg.constellation[tx_index])
            radius = np.sqrt(X * X + Y * Y)
            phi = np.arctan2(Y, X)
            ex_tx = _normalize_scalar(
                scalar * (radius / cfg.beam_waist_m) ** abs(q) * np.exp(1j * q * phi), dx
            )
        rx = _propagate(model, ex_tx, x, y, screens)
        rx = np.where(aperture, rx, 0.0)
        p_rx = _power(rx, dx)
        captured += p_rx
        for j, mode in enumerate(rx_basis):
            mode_power[j] += abs(np.sum(np.conj(mode) * rx) * dx * dx) ** 2
    captured /= n_real
    mode_power /= n_real
    photons_rx = photons * cfg.optical_efficiency * captured
    if captured <= 0.0 or photons_rx <= 0.0:
        return None, photons_rx
    probabilities = np.maximum(mode_power / captured, 0.0)
    other = max(0.0, 1.0 - float(np.sum(probabilities)))
    probabilities = np.append(probabilities, other)
    probabilities /= probabilities.sum()
    means = photons_rx * probabilities[:-1] + cfg.dark_counts_per_scalar_channel
    counts = rng.poisson(means)
    counts = counts + rng.normal(0.0, cfg.read_noise_electrons, len(counts))
    if float(np.max(counts)) <= 0.0:
        return None, photons_rx
    return int(np.argmax(counts)), photons_rx


def _intensity_symbol(tx_index: int, spec: CandidateSpec, cfg: MasterExperimentConfig,
                      model: TurbulenceModel,
                      screens: Tuple[List[np.ndarray], Optional[List[np.ndarray]]],
                      x: np.ndarray, y: np.ndarray, X: np.ndarray, Y: np.ndarray,
                      dx: float, aperture: np.ndarray, rng: np.random.Generator,
                      photons: float) -> Tuple[Optional[int], float]:
    """Four-level IM/DD control using the same candidate scalar source profile."""
    levels = np.asarray((0.4, 0.8, 1.2, 1.6), dtype=np.float64)
    n_real = cfg.coherence_realizations if spec.coherence != "coherent" else 1
    captured = 0.0
    for _ in range(n_real):
        source = _scalar_source(spec, cfg, X, Y, dx, rng)
        rx = _propagate(model, source, x, y, screens)
        rx = np.where(aperture, rx, 0.0)
        captured += _power(rx, dx)
    gain = cfg.optical_efficiency * captured / n_real
    pilot_photons = photons * cfg.intensity_pilot_fraction
    data_photons = photons - pilot_photons
    pilot_counts = rng.poisson(pilot_photons * gain + cfg.dark_counts_per_scalar_channel)
    gain_hat = max((float(pilot_counts) - cfg.dark_counts_per_scalar_channel) / max(pilot_photons, 1.0), 1e-12)
    true_level = float(levels[tx_index])
    observed = rng.poisson(data_photons * true_level * gain + cfg.dark_counts_per_scalar_channel)
    observed = max(0.0, observed + rng.normal(0.0, cfg.read_noise_electrons))
    thresholds = data_photons * levels * gain_hat
    return int(np.argmin(np.abs(thresholds - observed))), float(data_photons * gain)


def _ppm_symbol(tx_index: int, spec: CandidateSpec, cfg: MasterExperimentConfig,
                model: TurbulenceModel,
                screens: Tuple[List[np.ndarray], Optional[List[np.ndarray]]],
                x: np.ndarray, y: np.ndarray, X: np.ndarray, Y: np.ndarray,
                dx: float, aperture: np.ndarray, rng: np.random.Generator,
                photons: float) -> Tuple[Optional[int], float]:
    """Four-slot PPM control using the same candidate scalar source profile."""
    n_real = cfg.coherence_realizations if spec.coherence != "coherent" else 1
    captured = 0.0
    for _ in range(n_real):
        source = _scalar_source(spec, cfg, X, Y, dx, rng)
        rx = _propagate(model, source, x, y, screens)
        rx = np.where(aperture, rx, 0.0)
        captured += _power(rx, dx)
    photons_rx = photons * cfg.optical_efficiency * captured / n_real
    signal_count = int(rng.poisson(max(photons_rx, 0.0)))
    slot_counts = np.zeros(len(cfg.constellation), dtype=np.int64)
    if signal_count:
        sigma = cfg.ppm_jitter_sigma_slots
        if sigma <= 0.0:
            slot_probabilities = np.zeros(len(cfg.constellation), dtype=np.float64)
            slot_probabilities[tx_index] = 1.0
        else:
            # Integrate the Gaussian time-tag jitter over slot boundaries and
            # sample slot counts in one multinomial draw. This is equivalent to
            # assigning every photon an independent arrival time but avoids a
            # large per-photon array at high photon budgets.
            centre = tx_index + 0.5
            cdf = lambda z: 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
            slot_probabilities = np.asarray([
                cdf((slot + 1.0 - centre) / sigma) - cdf((slot - centre) / sigma)
                for slot in range(len(cfg.constellation))
            ], dtype=np.float64)
        lost_probability = max(0.0, 1.0 - float(np.sum(slot_probabilities)))
        outcomes = np.append(slot_probabilities, lost_probability)
        outcomes /= outcomes.sum()
        slot_counts += rng.multinomial(signal_count, outcomes)[:-1]
    dark = rng.poisson(cfg.dark_counts_per_scalar_channel, size=len(cfg.constellation))
    slot_counts += dark
    slot_counts = slot_counts + rng.normal(0.0, cfg.read_noise_electrons, len(slot_counts))
    if float(np.max(slot_counts)) <= 0.0:
        return None, photons_rx
    maxima = np.flatnonzero(slot_counts == np.max(slot_counts))
    return int(rng.choice(maxima)), photons_rx


def _metrics_from_accumulator(acc: _Accumulator, scheme: str, meta: Dict[str, Any]) -> Dict[str, Any]:
    return acc.summary(scheme, meta)


def _trial_metrics(tx_indices: np.ndarray, rx_indices: np.ndarray, n_states: int
                   ) -> Tuple[float, float]:
    """Return symbol error rate and mutual information for paired symbol trials.

    A received index of -1 denotes an erasure. Erasures are retained as a
    distinct output symbol in the confusion matrix and count as symbol errors.
    """
    tx = np.asarray(tx_indices, dtype=np.int64)
    rx = np.asarray(rx_indices, dtype=np.int64)
    if tx.size == 0 or tx.size != rx.size:
        return 1.0, 0.0
    erasure = rx < 0
    mapped_rx = np.where(erasure, n_states, rx)
    confusion = np.bincount(
        tx * (n_states + 1) + mapped_rx,
        minlength=n_states * (n_states + 1),
    ).reshape(n_states, n_states + 1)
    ser = float(np.mean(erasure | (rx != tx)))
    return ser, mutual_information_from_confusion(confusion)


def _paired_comparison(tx_indices: Sequence[int], skm_indices: Sequence[int],
                       baseline_indices: Sequence[int], n_states: int,
                       seed: int, n_boot: int = 500) -> Dict[str, Any]:
    """Paired, input-stratified bootstrap for SKM minus a reference method.

    Negative ``delta_ser`` and positive ``delta_mutual_information`` favour
    SKM. Resampling is within transmitted-symbol strata so the balanced input
    prior is preserved in every bootstrap replicate.
    """
    tx = np.asarray(tx_indices, dtype=np.int64)
    skm = np.asarray(skm_indices, dtype=np.int64)
    baseline = np.asarray(baseline_indices, dtype=np.int64)
    if tx.size == 0 or not (tx.size == skm.size == baseline.size):
        raise ValueError("paired trial arrays must be non-empty and have equal lengths")
    ser_skm, mi_skm = _trial_metrics(tx, skm, n_states)
    ser_base, mi_base = _trial_metrics(tx, baseline, n_states)
    delta_ser = ser_skm - ser_base
    delta_mi = mi_skm - mi_base

    strata = [np.flatnonzero(tx == state) for state in range(n_states)]
    rng = np.random.default_rng(seed)
    ser_deltas = np.empty(n_boot, dtype=np.float64)
    mi_deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = np.concatenate([
            rng.choice(indices, size=len(indices), replace=True)
            for indices in strata if len(indices)
        ])
        boot_ser_skm, boot_mi_skm = _trial_metrics(tx[chosen], skm[chosen], n_states)
        boot_ser_base, boot_mi_base = _trial_metrics(tx[chosen], baseline[chosen], n_states)
        ser_deltas[b] = boot_ser_skm - boot_ser_base
        mi_deltas[b] = boot_mi_skm - boot_mi_base
    ser_ci = np.quantile(ser_deltas, (0.025, 0.975))
    mi_ci = np.quantile(mi_deltas, (0.025, 0.975))
    return {
        "paired_trials": int(tx.size),
        "skm_ser": ser_skm,
        "baseline_ser": ser_base,
        "delta_ser_skm_minus_baseline": delta_ser,
        "delta_ser_ci95": [float(ser_ci[0]), float(ser_ci[1])],
        "skm_mutual_information_bits_per_symbol": mi_skm,
        "baseline_mutual_information_bits_per_symbol": mi_base,
        "delta_mutual_information_skm_minus_baseline": delta_mi,
        "delta_mutual_information_ci95": [float(mi_ci[0]), float(mi_ci[1])],
        "ser_interval_favours_skm": bool(ser_ci[1] < 0.0),
        "mi_interval_favours_skm": bool(mi_ci[0] > 0.0),
    }


def _screen_candidates(cfg: MasterExperimentConfig, specs: Sequence[CandidateSpec]) -> List[Dict[str, Any]]:
    x, y, X, Y, dx = _make_grid(cfg.grid_size, cfg.grid_extent_m)
    aperture = _aperture_mask(X, Y, cfg)
    m = len(cfg.constellation)
    accumulators = {s.candidate_id: _Accumulator(cfg.constellation) for s in specs}
    model = _make_turbulence(
        cfg, cfg.distance_m, cfg.screening_cn2, _derived_seed(cfg.seed, 1, 0, 0)
    )
    for trial in range(cfg.screening_trials_per_state * m):
        tx = trial % m
        screens = _draw_screen_bank(model, (cfg.grid_size, cfg.grid_size), dx, cfg.distance_m, cfg.n_screens)
        for ci, spec in enumerate(specs):
            rng = _seeded_rng(cfg.seed, 1, trial, ci, 1)
            rx_idx, q, valid, photons_rx = _skm_symbol(
                spec, tx, cfg, model, screens, x, y, X, Y, dx, aperture, rng,
                cfg.screening_photons,
            )
            accumulators[spec.candidate_id].add(tx, rx_idx, q=q, valid_fraction=valid,
                                                 photons_rx=photons_rx)
    rows = []
    for spec in specs:
        row = accumulators[spec.candidate_id].summary("SKM", {"candidate_id": spec.candidate_id})
        row.update(asdict(spec))
        row["candidate_id"] = spec.candidate_id
        rows.append(row)
    # Screening is exploratory only. Final selection is tested on independent seeds.
    rows.sort(key=lambda r: (-(1.0 - r["ser_ci95"][1]),
                             -r["mutual_information_bits_per_symbol"],
                             -(r["mean_valid_pixel_fraction"] or 0.0)))
    return rows


def _validate_shortlist(cfg: MasterExperimentConfig, shortlisted: Sequence[CandidateSpec],
                        phase: str = "selection_validation"
                        ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    x, y, X, Y, dx = _make_grid(cfg.grid_size, cfg.grid_extent_m)
    aperture = _aperture_mask(X, Y, cfg)
    m = len(cfg.constellation)
    rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []
    phase_codes = {"selection_validation": 2, "independent_confirmation": 3}
    if phase not in phase_codes:
        raise ValueError(f"unknown validation phase: {phase}")
    phase_code = phase_codes[phase]
    condition_id = 0
    for distance in cfg.validation_distances_m:
        for cn2 in cfg.validation_cn2_values:
            for amp_turb in cfg.validation_amplitude_turbulence_modes:
                for photons in cfg.photons_per_symbol:
                    condition_id += 1
                    base_seed = _derived_seed(cfg.seed, phase_code, condition_id, 0)
                    model = _make_turbulence(cfg, distance, cn2, base_seed,
                                             amplitude_turbulence=amp_turb)
                    acc = {spec.candidate_id: _Accumulator(cfg.constellation) for spec in shortlisted}
                    baselines = {(spec.candidate_id, name): _Accumulator(cfg.constellation)
                                 for spec in shortlisted for name in ("OAM_matched", "Intensity", "PPM")}
                    canonical_oam = _Accumulator(cfg.constellation)
                    canonical_oam_tx, canonical_oam_rx = _make_oam_basis(cfg, None, X, Y, dx)
                    paired_records = {
                        spec.candidate_id: {
                            "tx": [], "SKM": [], "OAM_matched": [], "Intensity": [], "PPM": []
                        } for spec in shortlisted
                    }
                    canonical_oam_rx_indices: List[int] = []
                    baseline_modes = {spec.candidate_id: _make_oam_basis(
                        cfg, CandidateSpec(spec.spatial_mode, spec.phase_front, spec.apodization, spec.coherence,
                                      0.0, spec.topology_radius_factor),
                        X, Y, dx
                    ) for spec in shortlisted}
                    for trial in range(cfg.validation_trials_per_state * m):
                        tx = trial % m
                        screens = _draw_screen_bank(model, (cfg.grid_size, cfg.grid_size), dx, distance, cfg.n_screens)
                        for ci, spec in enumerate(shortlisted):
                            rng = _seeded_rng(cfg.seed, phase_code, condition_id, trial, ci, 1)
                            rx_idx, q, valid, photons_rx = _skm_symbol(
                                spec, tx, cfg, model, screens, x, y, X, Y, dx, aperture, rng, photons,
                            )
                            acc[spec.candidate_id].add(tx, rx_idx, q=q, valid_fraction=valid,
                                                       photons_rx=photons_rx)
                            records = paired_records[spec.candidate_id]
                            records["tx"].append(tx)
                            records["SKM"].append(-1 if rx_idx is None else rx_idx)
                        for ci, spec in enumerate(shortlisted):
                            matched_spec = CandidateSpec(spec.spatial_mode, spec.phase_front,
                                                         spec.apodization, spec.coherence, 0.0,
                                                         spec.topology_radius_factor)
                            oam_tx, oam_rx = baseline_modes[spec.candidate_id]
                            rng_oam = _seeded_rng(cfg.seed, phase_code, condition_id, trial, ci, 2)
                            oam_idx, oam_ph = _oam_symbol(
                                tx, matched_spec, cfg, model, screens, oam_tx, oam_rx,
                                x, y, X, Y, dx, aperture, rng_oam, photons,
                            )
                            baselines[(spec.candidate_id, "OAM_matched")].add(tx, oam_idx, photons_rx=oam_ph)
                            paired_records[spec.candidate_id]["OAM_matched"].append(
                                -1 if oam_idx is None else oam_idx
                            )
                            rng_int = _seeded_rng(cfg.seed, phase_code, condition_id, trial, ci, 3)
                            int_idx, int_ph = _intensity_symbol(
                                tx, matched_spec, cfg, model, screens, x, y, X, Y,
                                dx, aperture, rng_int, photons,
                            )
                            baselines[(spec.candidate_id, "Intensity")].add(tx, int_idx, photons_rx=int_ph)
                            paired_records[spec.candidate_id]["Intensity"].append(
                                -1 if int_idx is None else int_idx
                            )
                            rng_ppm = _seeded_rng(cfg.seed, phase_code, condition_id, trial, ci, 4)
                            ppm_idx, ppm_ph = _ppm_symbol(
                                tx, matched_spec, cfg, model, screens, x, y, X, Y,
                                dx, aperture, rng_ppm, photons,
                            )
                            baselines[(spec.candidate_id, "PPM")].add(tx, ppm_idx, photons_rx=ppm_ph)
                            paired_records[spec.candidate_id]["PPM"].append(
                                -1 if ppm_idx is None else ppm_idx
                            )
                        rng_canonical_oam = _seeded_rng(
                            cfg.seed, phase_code, condition_id, trial, 999, 5
                        )
                        canonical_idx, canonical_ph = _oam_symbol(
                            tx, None, cfg, model, screens,
                            canonical_oam_tx, canonical_oam_rx,
                            x, y, X, Y, dx, aperture, rng_canonical_oam, photons,
                        )
                        canonical_oam.add(tx, canonical_idx, photons_rx=canonical_ph)
                        canonical_oam_rx_indices.append(-1 if canonical_idx is None else canonical_idx)
                    common = {
                        "distance_m": distance,
                        "cn2": cn2,
                        "rytov_variance": float(model.compute_rytov_variance()),
                        "photons_per_symbol": photons,
                        "grid_size": cfg.grid_size,
                        "n_screens": cfg.n_screens,
                        "amplitude_turbulence": amp_turb,
                        "trials_per_state": cfg.validation_trials_per_state,
                        "validation_seed": base_seed,
                        "phase": phase,
                    }
                    for spec in shortlisted:
                        result = _metrics_from_accumulator(acc[spec.candidate_id], "SKM", common.copy())
                        result["candidate_id"] = spec.candidate_id
                        rows.append(result)
                    for (matched_id, name), a in baselines.items():
                        result = _metrics_from_accumulator(a, name, common.copy())
                        result["candidate_id"] = matched_id
                        result["matched_profile"] = matched_id.rsplit("__pol", 1)[0]
                        rows.append(result)
                    rows.append(_metrics_from_accumulator(canonical_oam, "OAM_LG", common.copy()))
                    for pair_ci, spec in enumerate(shortlisted):
                        records = paired_records[spec.candidate_id]
                        for baseline_name in ("OAM_matched", "Intensity", "PPM"):
                            comparison = _paired_comparison(
                                records["tx"], records["SKM"], records[baseline_name],
                                m, seed=_derived_seed(cfg.seed, phase_code, condition_id, pair_ci,
                                                      10 + ("OAM_matched", "Intensity", "PPM").index(baseline_name)),
                            )
                            comparison.update(common.copy())
                            comparison["candidate_id"] = spec.candidate_id
                            comparison["baseline"] = baseline_name
                            paired_rows.append(comparison)
                        comparison = _paired_comparison(
                            records["tx"], records["SKM"], canonical_oam_rx_indices,
                            m, seed=_derived_seed(cfg.seed, phase_code, condition_id, pair_ci, 20),
                        )
                        comparison.update(common.copy())
                        comparison["candidate_id"] = spec.candidate_id
                        comparison["baseline"] = "OAM_LG"
                        paired_rows.append(comparison)
    return rows, paired_rows


def _grid_convergence(cfg: MasterExperimentConfig, shortlisted: Sequence[CandidateSpec]) -> List[Dict[str, Any]]:
    """Check source topological charge against grid refinement and XPOCK's estimator."""
    rows: List[Dict[str, Any]] = []
    for size in cfg.grid_convergence_sizes:
        if size < 16 or size % 2:
            continue
        x, y, X, Y, dx = _make_grid(size, cfg.grid_extent_m)
        for spec_index, spec in enumerate(shortlisted):
            radius = cfg.skyrmion_radius_m * spec.topology_radius_factor
            domain = (X * X + Y * Y) <= (radius + 1.5 * dx) ** 2
            for charge_index, charge in enumerate(cfg.constellation):
                rng = _seeded_rng(cfg.seed, 4, size, spec_index, charge_index)
                # Isolate discretization of the polarization texture from
                # realization-to-realization randomness in partially coherent
                # sources. The stochastic coherence is evaluated separately in
                # the photon-count validation stages.
                convergence_spec = replace(spec, coherence="coherent")
                ex, ey = _make_skm_source(convergence_spec, charge, cfg, X, Y, dx, rng)
                s0 = np.maximum(np.abs(ex) ** 2 + np.abs(ey) ** 2, 1e-15)
                stokes = np.stack((
                    (np.abs(ex) ** 2 - np.abs(ey) ** 2) / s0,
                    2.0 * np.real(ex * np.conj(ey)) / s0,
                    2.0 * np.imag(ex * np.conj(ey)) / s0,
                ))
                stokes /= np.maximum(np.linalg.norm(stokes, axis=0), 1e-12)[None, :, :]
                q_masked = solid_angle_charge(stokes, domain)
                q_xpock = TopologicalCharge(TopologicalChargeConfig(
                    charge_type="skyrmion", charge=1,
                    core_radius=cfg.skyrmion_radius_m / 10.0,
                )).compute_skyrmion_number(ex, ey)
                rows.append({
                    "grid_size": size,
                    "candidate_id": spec.candidate_id,
                    "coherence_used_for_convergence": "coherent_reference",
                    "transmitted_charge": charge,
                    "masked_receiver_estimator_q": float(q_masked),
                    "xpock_full_grid_q": float(q_xpock),
                    "absolute_error": abs(float(q_masked) - charge),
                    "xpock_absolute_error": abs(float(q_xpock) - charge),
                    "pass_masked_integer_test": abs(float(q_masked) - charge) < 0.05,
                })
    return rows


def _factor_effects(screening: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Summarize screening outcomes by each pre-registered factor level.

    These are descriptive main effects, not causal estimates: the candidate
    design is factorial, but the channel is stochastic and interactions may
    exist. Candidate-level rows remain available in screening.csv.
    """
    factors = ("spatial_mode", "phase_front", "apodization", "coherence",
               "polarization_rotation_rad", "topology_radius_factor")
    rows: List[Dict[str, Any]] = []
    for factor in factors:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for result in screening:
            level = str(result.get(factor))
            grouped.setdefault(level, []).append(result)
        for level, members in sorted(grouped.items()):
            rows.append({
                "factor": factor,
                "level": level,
                "candidate_count": len(members),
                "mean_ser": float(np.mean([r["ser"] for r in members])),
                "mean_mutual_information_bits_per_symbol": float(np.mean([
                    r["mutual_information_bits_per_symbol"] for r in members
                ])),
                "mean_success_wilson_lower_bound": float(np.mean([
                    1.0 - r["ser_ci95"][1] for r in members
                ])),
                "mean_valid_pixel_fraction": float(np.mean([
                    r["mean_valid_pixel_fraction"] or 0.0 for r in members
                ])),
            })
    return rows


def _receiver_complexity(scheme: str) -> int:
    """Receiver measurements required per symbol.

    SKM reads six analyzer intensities (H/V, D/A, R/L); OAM, intensity and
    PPM each read a single scalar measurement. Used for the Pareto frontier
    so a scheme is not judged on SER/MI alone — receiver cost matters.
    """
    if scheme == "SKM":
        return 6
    return 1


def _method_ranking(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rank stage-3 methods by fixed-decoder SER, worst SER, then mutual information."""
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["scheme"]), []).append(row)
    ranking = []
    for scheme, members in grouped.items():
        ranking.append({
            "scheme": scheme,
            "condition_count": len(members),
            "mean_ser": float(np.mean([r["ser"] for r in members])),
            "worst_condition_ser": float(np.max([r["ser"] for r in members])),
            "mean_ber": float(np.mean([r["ber"] for r in members])),
            "mean_mutual_information_bits_per_symbol": float(np.mean([
                r["mutual_information_bits_per_symbol"] for r in members
            ])),
        })
    ranking.sort(key=lambda r: (
        r["mean_ser"], r["worst_condition_ser"],
        -r["mean_mutual_information_bits_per_symbol"]
    ))
    for index, row in enumerate(ranking, start=1):
        row["rank"] = index
    return ranking


def _factor_interactions(screening: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Summarize every two-factor level combination from candidate screening.

    This is a descriptive interaction map. Because screening measurements are
    stochastic and share paired channels, it is used to identify promising
    combinations, not to assert causal effects without held-out validation.
    """
    factors = ("spatial_mode", "phase_front", "apodization", "coherence",
               "polarization_rotation_rad", "topology_radius_factor")
    rows: List[Dict[str, Any]] = []
    for factor_a, factor_b in itertools.combinations(factors, 2):
        grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for result in screening:
            key = (str(result.get(factor_a)), str(result.get(factor_b)))
            grouped.setdefault(key, []).append(result)
        for (level_a, level_b), members in sorted(grouped.items()):
            rows.append({
                "factor_a": factor_a,
                "level_a": level_a,
                "factor_b": factor_b,
                "level_b": level_b,
                "candidate_count": len(members),
                "mean_ser": float(np.mean([r["ser"] for r in members])),
                "mean_mutual_information_bits_per_symbol": float(np.mean([
                    r["mutual_information_bits_per_symbol"] for r in members
                ])),
                "mean_valid_pixel_fraction": float(np.mean([
                    r["mean_valid_pixel_fraction"] or 0.0 for r in members
                ])),
            })
    return rows


def _write_outputs(cfg: MasterExperimentConfig, screening: Sequence[Dict[str, Any]],
                   validation: Sequence[Dict[str, Any]], convergence: Sequence[Dict[str, Any]],
                   factor_effects: Sequence[Dict[str, Any]],
                   factor_interactions: Sequence[Dict[str, Any]],
                   paired_comparisons: Sequence[Dict[str, Any]],
                   confirmation: Sequence[Dict[str, Any]],
                   confirmation_paired_comparisons: Sequence[Dict[str, Any]],
                   method_ranking: Sequence[Dict[str, Any]],
                   selected_ids: Sequence[str], confirmation_candidate_id: str) -> Dict[str, str]:
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        import scipy

        _scipy_version = scipy.__version__
    except ImportError:  # scipy optional for version reporting only
        _scipy_version = None
    (out / "master_experiment.json").write_text(json.dumps({
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": _scipy_version,
        },
        "configuration": asdict(cfg),
        "candidate_count": len(screening),
        "full_candidate_space_count": len(generate_candidate_space()),
        "selected_candidate_ids": list(selected_ids),
        "screening": list(screening),
        "validation": list(validation),
        "grid_convergence": list(convergence),
        "factor_effects": list(factor_effects),
        "factor_interactions": list(factor_interactions),
        "paired_comparisons": list(paired_comparisons),
        "confirmation": list(confirmation),
        "confirmation_paired_comparisons": list(confirmation_paired_comparisons),
        "method_ranking": list(method_ranking),
        "confirmation_candidate_id": confirmation_candidate_id,
        "evidence_status": "SIMULATION_ONLY_NOT_PHYSICAL_VALIDATION",
    }, indent=2, default=str), encoding="utf-8")
    for filename, rows in (("screening.csv", screening), ("validation.csv", validation),
                           ("grid_convergence.csv", convergence),
                           ("factor_effects.csv", factor_effects),
                           ("factor_interactions.csv", factor_interactions),
                           ("paired_comparisons.csv", paired_comparisons),
                           ("confirmation.csv", confirmation),
                           ("confirmation_paired_comparisons.csv", confirmation_paired_comparisons),
                           ("method_ranking.csv", method_ranking)):
        if not rows:
            continue
        # Flatten list/dict values for a readable machine-readable CSV.
        keys = list(dict.fromkeys(k for row in rows for k in row.keys()))
        with (out / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list, tuple)) else v
                                  for k, v in row.items()})
    # Human-readable report for review; raw per-trial aggregates remain in JSON/CSV.
    scheme_names = sorted({r["scheme"] for r in validation})
    report_lines = [
        "# XPOCK Master Optical Communication Experiment",
        "",
        "**Evidence status: simulation only. No physical optical link was tested.**",
        "",
        f"Candidate space screened: {len(screening)} of {len(generate_candidate_space())} SKM configurations.",
        "",
        "## Screening shortlist",
        "",
        "| Candidate | SER | 95% SER interval | MI (bits/symbol) | Mean valid pixels |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in screening[:min(10, len(screening))]:
        report_lines.append(
            f"| `{row['candidate_id']}` | {row['ser']:.4f} | "
            f"[{row['ser_ci95'][0]:.4f}, {row['ser_ci95'][1]:.4f}] | "
            f"{row['mutual_information_bits_per_symbol']:.4f} | "
            f"{(row['mean_valid_pixel_fraction'] or 0.0):.3f} |"
        )
    report_lines.extend(["", "## Screening factor effects", "",
                         "Descriptive averages by each pre-registered factor level. These are not causal "
                         "estimates and do not substitute for candidate-level held-out validation.",
                         "", "| Factor | Level | Candidates | Mean SER | Mean MI | Mean valid pixels |",
                         "|---|---|---:|---:|---:|---:|"])
    for row in factor_effects:
        report_lines.append(
            f"| {row['factor']} | {row['level']} | {row['candidate_count']} | "
            f"{row['mean_ser']:.4f} | {row['mean_mutual_information_bits_per_symbol']:.4f} | "
            f"{row['mean_valid_pixel_fraction']:.3f} |"
        )
    report_lines.extend(["", "### Highest-information two-factor combinations", "",
                         "Descriptive screening aggregates only; the full 15-pair interaction map is in `factor_interactions.csv`.",
                         "", "| Factor A | Level A | Factor B | Level B | Candidates | Mean SER | Mean MI |",
                         "|---|---|---|---|---:|---:|---:|"])
    for row in sorted(factor_interactions,
                      key=lambda r: (-r["mean_mutual_information_bits_per_symbol"], r["mean_ser"]))[:20]:
        report_lines.append(
            f"| {row['factor_a']} | {row['level_a']} | {row['factor_b']} | {row['level_b']} | "
            f"{row['candidate_count']} | {row['mean_ser']:.4f} | "
            f"{row['mean_mutual_information_bits_per_symbol']:.4f} |"
        )
    report_lines.extend(["", "## Held-out validation summary", "",
                         "Averages below pool the configured validation conditions; use `validation.csv` "
                         "to inspect each distance, turbulence strength, photon budget and amplitude-screen mode.",
                         "", "| Method | Mean SER | Mean BER | Mean MI (bits/symbol) |", "|---|---:|---:|---:|"])
    for method in scheme_names:
        subset = [r for r in validation if r["scheme"] == method]
        if subset:
            report_lines.append(
                f"| {method} | {np.mean([r['ser'] for r in subset]):.4f} | "
                f"{np.mean([r['ber'] for r in subset]):.4f} | "
                f"{np.mean([r['mutual_information_bits_per_symbol'] for r in subset]):.4f} |"
            )
    report_lines.extend(["", "## Paired held-out comparisons", "",
                         "Deltas are SKM minus the named reference on the same transmitted symbols and the same channel realization. "
                         "Negative SER deltas and positive mutual-information deltas favour SKM. The intervals are paired, "
                         "input-stratified bootstrap 95% intervals; inspect individual conditions in `paired_comparisons.csv`.",
                         "", "| Reference | Mean ΔSER | Conditions where ΔSER CI favours SKM | Mean ΔMI |",
                         "|---|---:|---:|---:|"])
    for baseline in sorted({r["baseline"] for r in paired_comparisons}):
        subset = [r for r in paired_comparisons if r["baseline"] == baseline]
        report_lines.append(
            f"| {baseline} | {np.mean([r['delta_ser_skm_minus_baseline'] for r in subset]):.4f} | "
            f"{sum(bool(r['ser_interval_favours_skm']) for r in subset)}/{len(subset)} | "
            f"{np.mean([r['delta_mutual_information_skm_minus_baseline'] for r in subset]):.4f} |"
        )
    report_lines.extend(["", "## Independent stage-3 confirmation", "",
                         f"Candidate selected by stage-2 validation: `{confirmation_candidate_id}`.",
                         "This candidate alone is re-evaluated against all references using a disjoint seed range "
                         "and the configured confirmation trial count. The result is not used to reselect a different candidate.",
                         "", "| Method | Mean SER | Mean BER | Mean MI (bits/symbol) |", "|---|---:|---:|---:|"])
    for method in sorted({r["scheme"] for r in confirmation}):
        subset = [r for r in confirmation if r["scheme"] == method]
        if subset:
            report_lines.append(
                f"| {method} | {np.mean([r['ser'] for r in subset]):.4f} | "
                f"{np.mean([r['ber'] for r in subset]):.4f} | "
                f"{np.mean([r['mutual_information_bits_per_symbol'] for r in subset]):.4f} |"
            )
    report_lines.extend(["", "### Confirmation paired comparisons", "",
                         "| Reference | Mean ΔSER | Candidate-condition intervals favouring SKM | Mean ΔMI |",
                         "|---|---:|---:|---:|"])
    for baseline in sorted({r["baseline"] for r in confirmation_paired_comparisons}):
        subset = [r for r in confirmation_paired_comparisons if r["baseline"] == baseline]
        if subset:
            report_lines.append(
                f"| {baseline} | {np.mean([r['delta_ser_skm_minus_baseline'] for r in subset]):.4f} | "
                f"{sum(bool(r['ser_interval_favours_skm']) for r in subset)}/{len(subset)} | "
                f"{np.mean([r['delta_mutual_information_skm_minus_baseline'] for r in subset]):.4f} |"
            )
    report_lines.extend(["", "## Overall method ranking — independent confirmation", "",
                         "Ranked by fixed-decoder mean SER, then worst-condition SER, then mutual information. "
                         "This is the stage-3 result for the single candidate selected in stage 2.",
                         "", "| Rank | Method | Mean SER | Worst SER | Mean BER | Mean MI (bits/symbol) |",
                         "|---:|---|---:|---:|---:|---:|"])
    for row in method_ranking:
        report_lines.append(
            f"| {row['rank']} | {row['scheme']} | {row['mean_ser']:.4f} | "
            f"{row['worst_condition_ser']:.4f} | {row['mean_ber']:.4f} | "
            f"{row['mean_mutual_information_bits_per_symbol']:.4f} |"
        )
    passing = sum(bool(r["pass_masked_integer_test"]) for r in convergence)
    report_lines.extend([
        "", "## Grid-convergence checks", "",
        f"Masked source-charge checks passed: {passing}/{len(convergence)}. "
        "The XPOCK full-grid estimator is also recorded separately because zero-intensity regions "
        "do not have a defined polarization state.",
        "", "## Interpretation and limitations", "",
        "- Screening, stage-2 validation and stage-3 confirmation use disjoint deterministic seed ranges. Stage-3 does not select a replacement candidate.",
        "- Paired comparisons reuse the same transmitted symbol and atmospheric screen realization for SKM and each reference. Their bootstrap intervals quantify sampling uncertainty under this model, not uncertainty in the model itself.",
        "- Confidence intervals across many condition/method comparisons are pointwise 95% intervals; no family-wise multiple-comparison correction is applied. Treat borderline findings as exploratory.",
        "- SER's Wilson interval is the primary independent-symbol interval; BER's Wilson interval treats within-symbol bit errors as binomial and can be optimistic when bit errors cluster.",
        "- Every modulation method receives the same paired phase/amplitude screen realization within a trial; OAM, intensity and PPM use the same scalar spatial/phase/apodization/coherence profile as the SKM candidate they accompany.",
        "- SKM uses six analyzer channels in three bases; the total photon budget is divided equally among the three bases.",
        "- Poisson shot noise, per-pixel polarimeter dark counts, per-scalar-channel dark counts and Gaussian read noise are included. Detector parameters are assumptions, not measured hardware specifications.",
        "- The intensity receiver uses a 10% pilot by default to estimate channel gain; this pilot is charged against its total photon budget.",
        "- OAM_LG is the canonical XPOCK Laguerre-Gaussian mode reference; OAM_matched is a candidate-profile azimuthal-mode control. Both use idealized orthonormal mode sorters and need hardware calibration.",
        "- PPM uses ideal time tagging with configurable slot jitter; its time-slot model does not include pulse-shape dispersion or clock-recovery implementation.",
        "- Gaussian-Schell coherence is represented by an ensemble of complex source fields; the existing scalar CoherenceModel output is not treated as a Jones field.",
        "- The atmospheric channel is XPOCK's split-step von Karman model. It does not include polarization-dependent turbulence, birefringence, pointing jitter, detector saturation, or a calibrated receiver optical train.",
        "- The current propagation solver is narrowband and spatial. Temporal pulse shapes are not optimized because the solver does not yet propagate a broadband spatiotemporal field; PPM is included as a timing reference.",
        "- A higher validation score means only better performance within this tested model, parameter space and receiver assumptions. It does not establish physical superiority.",
        "", "## Files", "",
        "`master_experiment.json`, `screening.csv`, `factor_effects.csv`, `factor_interactions.csv`, `validation.csv`, `paired_comparisons.csv`, `confirmation.csv`, `confirmation_paired_comparisons.csv`, `method_ranking.csv`, `grid_convergence.csv`, and `validation_ber.png` contain the machine-readable results and visualization.",
    ])
    (out / "MASTER_EXPERIMENT_REPORT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    plot_path = out / "validation_ber.png"
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 5))
        series = sorted({(r["scheme"], r.get("candidate_id")) for r in validation})
        budgets = sorted({r["metadata"].get("photons_per_symbol") for r in validation})
        # Average only over distance/turbulence for each validated candidate and baseline.
        for method, candidate_id in series:
            xs, ys = [], []
            label = method if candidate_id is None else f"SKM: {candidate_id}"
            for budget in budgets:
                subset = [r["ber"] for r in validation
                          if r["scheme"] == method and r.get("candidate_id") == candidate_id
                          and r["metadata"].get("photons_per_symbol") == budget]
                if subset:
                    xs.append(budget)
                    ys.append(float(np.mean(subset)))
            if xs:
                ax.plot(xs, ys, marker="o", label=label)
        ax.set_xscale("log")
        ax.set_xlabel("Mean launched photons per data symbol")
        ax.set_ylabel("Bit error rate")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_path, dpi=160)
        plt.close(fig)
    except Exception:
        plot_path = Path("")
    return {
        "json": str(out / "master_experiment.json"),
        "report": str(out / "MASTER_EXPERIMENT_REPORT.md"),
        "screening_csv": str(out / "screening.csv"),
        "validation_csv": str(out / "validation.csv"),
        "grid_convergence_csv": str(out / "grid_convergence.csv"),
        "factor_effects_csv": str(out / "factor_effects.csv"),
        "factor_interactions_csv": str(out / "factor_interactions.csv"),
        "paired_comparisons_csv": str(out / "paired_comparisons.csv"),
        "method_ranking_csv": str(out / "method_ranking.csv"),
        "confirmation_csv": str(out / "confirmation.csv"),
        "confirmation_paired_comparisons_csv": str(out / "confirmation_paired_comparisons.csv"),
        "plot": str(plot_path) if str(plot_path) not in ("", ".") else "not_generated",
    }


def run_master_experiment(cfg: Optional[MasterExperimentConfig] = None) -> Dict[str, Any]:
    """Run factorial screening, held-out ranking, independent confirmation and exports."""
    cfg = cfg or MasterExperimentConfig()
    cfg.validate()
    specs = generate_candidate_space()
    if cfg.candidate_limit is not None and cfg.candidate_limit < len(specs):
        indices = np.linspace(0, len(specs) - 1, cfg.candidate_limit).round().astype(int)
        specs = [specs[i] for i in indices]

    # Stage 1: exploratory full-factorial candidate screening.
    screening = _screen_candidates(cfg, specs)
    by_id = {s.candidate_id: s for s in specs}
    shortlisted: List[CandidateSpec] = []
    seen_profiles = set()
    # Prefer distinct spatial/phase/apodization/coherence/topology profiles so
    # selection does not spend every validation slot on global basis rotations.
    for row in screening:
        candidate = by_id[row["candidate_id"]]
        profile = CandidateSpec(candidate.spatial_mode, candidate.phase_front,
                                candidate.apodization, candidate.coherence, 0.0,
                                candidate.topology_radius_factor).candidate_id
        if profile not in seen_profiles:
            shortlisted.append(candidate)
            seen_profiles.add(profile)
        if len(shortlisted) >= min(cfg.top_k, len(specs)):
            break
    if len(shortlisted) < min(cfg.top_k, len(specs)):
        for row in screening:
            candidate = by_id[row["candidate_id"]]
            if candidate not in shortlisted:
                shortlisted.append(candidate)
            if len(shortlisted) >= min(cfg.top_k, len(specs)):
                break
    selected_ids = [candidate.candidate_id for candidate in shortlisted]

    # Stage 2: selection validation on a seed range disjoint from screening.
    validation, paired_comparisons = _validate_shortlist(
        cfg, shortlisted, phase="selection_validation"
    )
    skm_rows = [r for r in validation if r["scheme"] == "SKM"]
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in skm_rows:
        groups.setdefault(row["candidate_id"], []).append(row)
    aggregate = []
    for cid, group in groups.items():
        aggregate.append({
            "candidate_id": cid,
            "mean_mutual_information_bits_per_symbol": float(np.mean([
                r["mutual_information_bits_per_symbol"] for r in group
            ])),
            "mean_ser": float(np.mean([r["ser"] for r in group])),
            "worst_ser": float(np.max([r["ser"] for r in group])),
            "mean_valid_pixel_fraction": float(np.mean([
                r["mean_valid_pixel_fraction"] or 0.0 for r in group
            ])),
        })
    aggregate.sort(key=lambda r: (
        r["mean_ser"], r["worst_ser"],
        -r["mean_mutual_information_bits_per_symbol"]
    ))
    if not aggregate:
        raise RuntimeError("No SKM candidate produced a validation result")

    # Stage 3: confirm the stage-2 winner once, on entirely new random seeds.
    # Confirmation cannot change the selected candidate; it only tests whether
    # its apparent advantage survives an independent repeat.
    confirmation_candidate_id = aggregate[0]["candidate_id"]
    confirmation_spec = by_id[confirmation_candidate_id]
    confirmation_cfg = replace(
        cfg,
        validation_trials_per_state=cfg.confirmation_trials_per_state,
    )
    confirmation_cfg.validate()
    confirmation, confirmation_paired_comparisons = _validate_shortlist(
        confirmation_cfg, [confirmation_spec], phase="independent_confirmation"
    )

    method_ranking = _method_ranking(confirmation)
    convergence = _grid_convergence(cfg, shortlisted)
    factor_effects = _factor_effects(screening)
    factor_interactions = _factor_interactions(screening)
    outputs = _write_outputs(
        cfg, screening, validation, convergence, factor_effects, factor_interactions,
        paired_comparisons, confirmation, confirmation_paired_comparisons,
        method_ranking, selected_ids, confirmation_candidate_id,
    )
    report = {
        "candidate_count": len(specs),
        "full_candidate_space_count": len(generate_candidate_space()),
        "screening_results": screening,
        "selected_candidate_ids": selected_ids,
        "validation_results": validation,
        "validation_ranking": aggregate,
        "confirmation_candidate_id": confirmation_candidate_id,
        "confirmation_results": confirmation,
        "confirmation_paired_comparisons": confirmation_paired_comparisons,
        "method_ranking": method_ranking,
        "grid_convergence": convergence,
        "factor_effects": factor_effects,
        "factor_interactions": factor_interactions,
        "paired_comparisons": paired_comparisons,
        "outputs": outputs,
        "evidence_status": "SIMULATION_ONLY_NOT_PHYSICAL_VALIDATION",
        "important_interpretation": (
            "The candidate is selected using stage-2 held-out validation and then independently repeated "
            "using stage-3 seeds. Any apparent advantage remains limited to this model, parameter space, "
            "and receiver assumptions; physical validation is still required."
        ),
    }
    return report


__all__ = [
    "CandidateSpec", "MasterExperimentConfig", "analyzer_intensities",
    "generate_candidate_space", "mutual_information_from_confusion",
    "mutual_information_bootstrap_interval",
    "run_master_experiment", "solid_angle_charge", "stokes_from_counts",
    "wilson_interval", "_factor_effects", "_factor_interactions", "_method_ranking",
]
