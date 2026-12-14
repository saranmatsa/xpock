#!/usr/bin/env python3
"""Run the XPOCK master structured-light communication experiment.

Examples:
    python examples/run_master_experiment.py --quick
    python examples/run_master_experiment.py
"""
from __future__ import annotations

import argparse
import json

from xpock.wave_info.master_experiment import MasterExperimentConfig, run_master_experiment


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the XPOCK master optical experiment")
    parser.add_argument("--quick", action="store_true",
                        help="Use a reduced held-out matrix for an execution smoke test")
    parser.add_argument("--output", default=None,
                        help="Override the result directory (default: xpock_output/master_experiment)")
    parser.add_argument("--candidate-limit", type=int, default=None,
                        help="Screen only an evenly spaced subset of the 648 candidates")
    parser.add_argument("--top-k", type=int, default=None,
                        help="Number of diverse candidates to validate")
    parser.add_argument("--screening-trials-per-state", type=int, default=None,
                        help="Independent screening trials per topological symbol")
    parser.add_argument("--validation-trials-per-state", type=int, default=None,
                        help="Independent stage-2 trials per symbol and condition")
    parser.add_argument("--confirmation-trials-per-state", type=int, default=None,
                        help="Independent stage-3 confirmation trials per symbol and condition")
    parser.add_argument("--seed", type=int, default=None,
                        help="Master reproducibility seed")
    args = parser.parse_args()

    cfg = MasterExperimentConfig()
    if args.quick:
        cfg.grid_size = 64
        cfg.n_screens = 2
        cfg.screening_trials_per_state = 2
        cfg.validation_cn2_values = (0.0, 1.0e-12)
        cfg.validation_distances_m = (100.0,)
        cfg.photons_per_symbol = (1.0e4, 1.0e5)
        cfg.validation_trials_per_state = 2
        cfg.confirmation_trials_per_state = 1
        cfg.top_k = 2
        cfg.candidate_limit = 24
        cfg.coherence_realizations = 2
        cfg.grid_convergence_sizes = (32, 48, 64)
    # Explicit CLI overrides apply after --quick, so one command can scale
    # a pilot without editing source files.
    if args.candidate_limit is not None:
        cfg.candidate_limit = args.candidate_limit
    if args.top_k is not None:
        cfg.top_k = args.top_k
    if args.screening_trials_per_state is not None:
        cfg.screening_trials_per_state = args.screening_trials_per_state
    if args.validation_trials_per_state is not None:
        cfg.validation_trials_per_state = args.validation_trials_per_state
    if args.confirmation_trials_per_state is not None:
        cfg.confirmation_trials_per_state = args.confirmation_trials_per_state
    if args.seed is not None:
        cfg.seed = args.seed
    if args.output:
        cfg.output_dir = args.output

    report = run_master_experiment(cfg)
    print(json.dumps({
        "candidate_count": report["candidate_count"],
        "selected_candidate_ids": report["selected_candidate_ids"],
        "validation_ranking": report["validation_ranking"],
        "confirmation_candidate_id": report["confirmation_candidate_id"],
        "method_ranking": report["method_ranking"],
        "outputs": report["outputs"],
        "evidence_status": report["evidence_status"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
