"""Unit tests for the reproducible master optical experiment."""
import numpy as np
import pytest

from xpock.core import PolarizationState
from xpock.properties import (
    PolarizationConfig,
    PolarizationTexture,
    TopologicalCharge,
    TopologicalChargeConfig,
)
from xpock.wave_info.master_experiment import (
    CandidateSpec,
    MasterExperimentConfig,
    _gaussian_schell_scalar,
    _make_skm_source,
    analyzer_intensities,
    generate_candidate_space,
    mutual_information_bootstrap_interval,
    _make_grid,
    _make_oam_basis,
    _paired_comparison,
    _trial_metrics,
    _factor_interactions,
    _method_ranking,
    _make_turbulence,
    mutual_information_from_confusion,
    solid_angle_charge,
    stokes_from_counts,
    wilson_interval,
)


def _unit_stokes(ex, ey):
    s0 = np.maximum(np.abs(ex) ** 2 + np.abs(ey) ** 2, 1e-15)
    vec = np.stack((
        (np.abs(ex) ** 2 - np.abs(ey) ** 2) / s0,
        2.0 * np.real(ex * np.conj(ey)) / s0,
        2.0 * np.imag(ex * np.conj(ey)) / s0,
    ))
    return vec / np.maximum(np.linalg.norm(vec, axis=0), 1e-12)[None, :, :]


def test_candidate_space_is_large_and_unique():
    candidates = generate_candidate_space()
    assert len(candidates) == 648
    assert len({item.candidate_id for item in candidates}) == len(candidates)
    assert {item.topology_radius_factor for item in candidates} == {0.75, 1.0, 1.25}


def test_analyzer_outputs_reconstruct_xpock_stokes_signs():
    ex = np.array([[1.0 + 0.0j, 0.7 + 0.2j]])
    ey = np.array([[0.2 + 0.5j, 0.3 - 0.4j]])
    h, v, d, a, r, l = analyzer_intensities(ex, ey)
    measured = [
        (h - v) / (h + v),
        (d - a) / (d + a),
        (r - l) / (r + l),
    ]
    expected = _unit_stokes(ex, ey)
    for got, want in zip(measured, expected):
        np.testing.assert_allclose(got, want, atol=1e-12)


def test_count_based_stokes_reconstruction_matches_ideal_projection():
    ex = np.array([[0.8 + 0.0j, 0.5 + 0.2j]])
    ey = np.array([[0.2 + 0.4j, 0.7 - 0.1j]])
    images = analyzer_intensities(ex, ey)
    reconstructed, dop = stokes_from_counts(images)
    np.testing.assert_allclose(reconstructed, _unit_stokes(ex, ey), atol=1e-12)
    assert np.all(dop > 0.99)


@pytest.mark.parametrize("charge", [-2, -1, 1, 2])
def test_lattice_solid_angle_matches_xpock_topological_charge(charge):
    size = 64
    coords = np.linspace(-0.025, 0.025, size)
    X, Y = np.meshgrid(coords, coords, indexing="xy")
    radius = 0.008
    ex, ey = PolarizationTexture(PolarizationConfig(
        state=PolarizationState.SKYRMIONIC,
        skyrmion_radius=radius,
        skyrmion_charge=charge,
    )).evaluate(X, Y)
    domain = X * X + Y * Y <= (radius + 1.5 * (coords[1] - coords[0])) ** 2
    measured = solid_angle_charge(_unit_stokes(ex, ey), domain)
    reference = TopologicalCharge(TopologicalChargeConfig(
        charge_type="skyrmion", charge=1,
    )).compute_skyrmion_number(ex, ey)
    assert abs(measured - charge) < 1e-6
    assert abs(reference - charge) < 1e-6


def test_xpock_source_generator_preserves_unit_total_launch_power():
    cfg = MasterExperimentConfig(grid_size=64)
    coords = np.linspace(-cfg.grid_extent_m / 2, cfg.grid_extent_m / 2, cfg.grid_size)
    X, Y = np.meshgrid(coords, coords, indexing="xy")
    spec = CandidateSpec("gaussian", "flat", "none", "coherent", 0.0)
    ex, ey = _make_skm_source(spec, 1, cfg, X, Y, coords[1] - coords[0], np.random.default_rng(4))
    dx = coords[1] - coords[0]
    energy = (np.sum(np.abs(ex) ** 2) + np.sum(np.abs(ey) ** 2)) * dx * dx
    assert energy == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("radius_factor", [0.75, 1.0, 1.25])
def test_topology_radius_factor_preserves_the_encoded_charge(radius_factor):
    cfg = MasterExperimentConfig(grid_size=96)
    coords = np.linspace(-cfg.grid_extent_m / 2, cfg.grid_extent_m / 2, cfg.grid_size)
    X, Y = np.meshgrid(coords, coords, indexing="xy")
    spec = CandidateSpec("gaussian", "flat", "none", "coherent", 0.0, radius_factor)
    ex, ey = _make_skm_source(spec, -2, cfg, X, Y, coords[1] - coords[0], np.random.default_rng(9))
    q = solid_angle_charge(_unit_stokes(ex, ey))
    assert q == pytest.approx(-2.0, abs=1e-6)


def test_gaussian_schell_realization_is_reproducible_and_nontrivial():
    envelope = np.ones((32, 32), dtype=np.complex128)
    a = _gaussian_schell_scalar(envelope, 1e-3, 5e-3, np.random.default_rng(10))
    b = _gaussian_schell_scalar(envelope, 1e-3, 5e-3, np.random.default_rng(10))
    c = _gaussian_schell_scalar(envelope, 1e-3, 5e-3, np.random.default_rng(11))
    np.testing.assert_allclose(a, b)
    assert not np.allclose(a, c)


def test_information_and_confidence_metrics():
    perfect = np.zeros((4, 5), dtype=int)
    np.fill_diagonal(perfect, 40)
    assert mutual_information_from_confusion(perfect) == pytest.approx(2.0)
    lo, hi = mutual_information_bootstrap_interval(perfect, seed=1, n_boot=80)
    assert 0.0 <= lo <= 2.0 and 0.0 <= hi <= 2.0 and lo <= hi
    lo, hi = wilson_interval(0, 100)
    assert lo == pytest.approx(0.0, abs=1e-12)
    assert 0.0 < hi < 0.05


def test_config_rejects_non_power_of_two_constellation():
    cfg = MasterExperimentConfig(constellation=(-1, 0, 1))
    with pytest.raises(ValueError, match="power-of-two"):
        cfg.validate()


def test_canonical_lg_oam_basis_is_orthonormal_after_aperture():
    cfg = MasterExperimentConfig(grid_size=64)
    x, y, X, Y, dx = _make_grid(cfg.grid_size, cfg.grid_extent_m)
    tx, rx = _make_oam_basis(cfg, None, X, Y, dx)
    for basis in (tx, rx):
        gram = np.asarray([[np.sum(np.conj(a) * b) * dx * dx for b in basis] for a in basis])
        np.testing.assert_allclose(gram, np.eye(len(basis)), atol=1e-8)


def test_paired_bootstrap_detects_ser_advantage_and_keeps_fixed_input_prior():
    tx = np.tile(np.arange(4, dtype=np.int64), 12)
    perfect = tx.copy()
    permuted = (tx + 1) % 4
    ser, mi = _trial_metrics(tx, perfect, 4)
    assert ser == 0.0
    assert mi == pytest.approx(2.0)
    # MI is invariant to a one-to-one output-label permutation; the fixed
    # decoder's SER still detects that every symbol maps to the wrong label.
    paired = _paired_comparison(tx, perfect, permuted, 4, seed=77, n_boot=120)
    assert paired["delta_ser_skm_minus_baseline"] == pytest.approx(-1.0)
    assert paired["delta_ser_ci95"] == pytest.approx([-1.0, -1.0])
    assert paired["delta_mutual_information_skm_minus_baseline"] == pytest.approx(0.0)


def test_factor_interactions_cover_all_fifteen_factor_pairs():
    screening = []
    for mode in ("gaussian", "hermite_gaussian"):
        for phase in ("flat", "tilt_x"):
            screening.append({
                "spatial_mode": mode,
                "phase_front": phase,
                "apodization": "none",
                "coherence": "coherent",
                "polarization_rotation_rad": 0.0,
                "topology_radius_factor": 1.0,
                "ser": 0.1,
                "mutual_information_bits_per_symbol": 1.8,
                "mean_valid_pixel_fraction": 0.9,
            })
    effects = _factor_interactions(screening)
    assert len({(r["factor_a"], r["factor_b"]) for r in effects}) == 15
    assert all(r["candidate_count"] >= 1 for r in effects)


def test_config_rejects_negative_dark_counts_and_invalid_detector_fraction():
    with pytest.raises(ValueError, match="detector noise"):
        MasterExperimentConfig(dark_counts_per_scalar_channel=-1.0).validate()
    with pytest.raises(ValueError, match="minimum_valid_pixel_fraction"):
        MasterExperimentConfig(minimum_valid_pixel_fraction=1.2).validate()


def test_zero_turbulence_split_step_preserves_power():
    cfg = MasterExperimentConfig(grid_size=64, n_screens=3)
    x, y, X, Y, dx = _make_grid(cfg.grid_size, cfg.grid_extent_m)
    source = np.exp(-(X * X + Y * Y) / (cfg.beam_waist_m ** 2)).astype(np.complex128)
    model = _make_turbulence(
        cfg, distance=100.0, cn2=0.0, seed=123, amplitude_turbulence=False
    )
    received = model.propagate(source, x, y)
    launch_power = float(np.sum(np.abs(source) ** 2) * dx * dx)
    receive_power = float(np.sum(np.abs(received) ** 2) * dx * dx)
    assert receive_power == pytest.approx(launch_power, rel=1e-10, abs=1e-12)


def test_method_ranking_uses_fixed_decoder_ser_before_mutual_information():
    rows = [
        {"scheme": "SKM", "ser": 0.10, "ber": 0.05, "mutual_information_bits_per_symbol": 1.7},
        {"scheme": "SKM", "ser": 0.20, "ber": 0.10, "mutual_information_bits_per_symbol": 1.8},
        {"scheme": "PPM", "ser": 0.00, "ber": 0.00, "mutual_information_bits_per_symbol": 1.5},
        {"scheme": "PPM", "ser": 0.00, "ber": 0.00, "mutual_information_bits_per_symbol": 1.5},
    ]
    ranking = _method_ranking(rows)
    assert ranking[0]["scheme"] == "PPM"
    assert ranking[0]["rank"] == 1
    assert ranking[1]["mean_ser"] == pytest.approx(0.15)
