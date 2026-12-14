# XPOCK master experiment — apply instructions

This archive is an overlay for the root of `https://github.com/saranmatsa/xpock`.
It adds a reproducible structured-light communication experiment; it does not
modify existing XPOCK source files.

## Files in this bundle

- `xpock/src/xpock/wave_info/master_experiment.py` — experiment engine.
- `xpock/tests/test_master_experiment.py` — tests for the estimator, source
  configurations, statistics, interaction analysis, channel sanity and ranking.
- `xpock/examples/run_master_experiment.py` — command-line runner.
- `xpock/docs/MASTER_EXPERIMENT_PROTOCOL.md` — full protocol, assumptions,
  limitations and interpretation guidance.

## Apply

Extract the archive into the repository root, preserving the included `xpock/`
paths. Then, from the repository root:

```bash
pip install -e .
python -m pytest xpock/tests/test_master_experiment.py -q
python xpock/examples/run_master_experiment.py --quick
```

The quick run is only an integration/smoke check. It deliberately reduces the
candidate space, channel conditions and trial counts. Do not use its results to
claim that any modulation scheme is superior.

## Pilot and full experiment

A smaller research pilot, still substantially more informative than `--quick`:

```bash
python xpock/examples/run_master_experiment.py \
  --candidate-limit 72 \
  --top-k 3 \
  --screening-trials-per-state 8 \
  --validation-trials-per-state 50 \
  --confirmation-trials-per-state 100 \
  --seed 20261213
```

The full factorial run evaluates all 648 SKM configurations:

```bash
python xpock/examples/run_master_experiment.py \
  --top-k 3 \
  --screening-trials-per-state 8 \
  --validation-trials-per-state 50 \
  --confirmation-trials-per-state 100 \
  --seed 20261213
```

The full run is computationally expensive. Increase stage-2 and stage-3 trials
for tighter statistical intervals; use a fixed seed when comparing revisions.
The code records all settings and software versions in `master_experiment.json`.

## Outputs

By default, results are written to `xpock_output/master_experiment/`:

- `MASTER_EXPERIMENT_REPORT.md`
- `master_experiment.json`
- `screening.csv`
- `factor_effects.csv` and `factor_interactions.csv`
- `validation.csv` and `paired_comparisons.csv`
- `confirmation.csv`, `confirmation_paired_comparisons.csv` and `method_ranking.csv`
- `grid_convergence.csv`
- `validation_ber.png`

## Interpretation

This is a **simulation experiment only**. It does not operate an optical
transmitter, detector, telescope, or atmospheric link. The PPM time-slot
reference, OAM mode sorters, detector calibration, and some channel effects are
idealized. Consult the protocol before interpreting the ranking or extending
the simulator. A simulation result is not physical validation.
