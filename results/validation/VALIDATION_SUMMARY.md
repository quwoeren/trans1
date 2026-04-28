# Validation Summary

Date: 2026-04-28

This is engineering validation and repair only. It does not claim final paper performance.

## Repository State

The workspace is not a Git repository:

```text
fatal: not a git repository (or any of the parent directories): .git
```

Required project documents are present and consistently describe a lightweight simulator-first Phase 1. The current codebase contains the simulator, baselines, MAPPO, HGS-MARL, tests, configs, scripts, and validation-only Gazebo bridge skeleton.

## Gate Status

| Gate | Status | Notes |
| --- | --- | --- |
| Gate 0: repository/docs/API inspection | Pass | Required folders/docs/API present; scope respected. |
| Gate 1: unit tests | Pass | 72 tests initially passed; after repairs the suite expanded and still passed. |
| Gate 2: environment invariants | Pass | Passed after adding `isolated_agents` metric and belief entropy invariant coverage. |
| Gate 3: reproducibility | Pass | Added missing validator; same-seed and different-seed checks passed. |
| Gate 4: baseline sanity | Pass | Baselines generated finite metrics; sanity checks passed with diagnostic timing for GreedyBeliefSearch. |
| Gate 5: MAPPO smoke training | Pass | Passed after checkpoint and finite update diagnostic repair. |
| Gate 6: HGS-MARL smoke training | Pass | Passed after checkpoint and finite update diagnostic repair. |

## Commands Executed

```powershell
git status
python -m pytest --collect-only -q
python -m pytest -q
python scripts/validate_env_invariants.py
python -m pytest tests/test_validate_env_invariants.py -q
python scripts/validate_reproducibility.py
python -m pytest tests/test_validate_reproducibility.py -q
python scripts/run_baselines.py --help
python scripts/run_baselines.py --seeds 5 --max-steps 100 --results-dir results/validation/baselines_gate4
python scripts/train_mappo.py --help
python scripts/train_mappo.py --config configs/mappo.yaml --episodes 5 --metrics-path results/validation/mappo_smoke/train_metrics.csv --checkpoint-path results/validation/mappo_smoke/mappo_checkpoint.pt
python scripts/evaluate.py --method mappo --checkpoint results/validation/mappo_smoke/mappo_checkpoint.pt --num-seeds 1 --num-episodes 1 --output-dir results/validation/mappo_smoke/eval
python -m pytest tests/test_mappo_shapes.py -q
python scripts/train_hgs_marl.py --help
python scripts/train_hgs_marl.py --config configs/hgs_marl.yaml --episodes 5 --metrics-path results/validation/hgs_smoke/train_metrics.csv --checkpoint-path results/validation/hgs_smoke/hgs_checkpoint.pt
python scripts/evaluate.py --method hgs_marl --checkpoint results/validation/hgs_smoke/hgs_checkpoint.pt --num-seeds 1 --num-episodes 1 --output-dir results/validation/hgs_smoke/eval
python -m pytest tests/test_hgs_policy_shapes.py -q
```

Final broad verification:

```text
python -m pytest -q
........................................................................ [ 96%]
...                                                                      [100%]
```

Final test count after added validation tests and smoke assertions: 75 tests passed.

## Files Changed

Code and tests:

- `envs/coverage_search_env.py`
- `scripts/validate_env_invariants.py`
- `tests/test_validate_env_invariants.py`
- `scripts/validate_reproducibility.py`
- `tests/test_validate_reproducibility.py`
- `algorithms/mappo/trainer.py`
- `scripts/train_mappo.py`
- `tests/test_mappo_shapes.py`
- `algorithms/hgs_marl/trainer.py`
- `scripts/train_hgs_marl.py`
- `tests/test_hgs_policy_shapes.py`

Validation reports and logs:

- `results/validation/GATE0_REPOSITORY_REPORT.md`
- `results/validation/GATE1_UNIT_TEST_REPORT.md`
- `results/validation/GATE2_ENV_INVARIANT_REPORT.md`
- `results/validation/GATE3_REPRODUCIBILITY_REPORT.md`
- `results/validation/GATE4_BASELINE_SANITY_REPORT.md`
- `results/validation/GATE5_MAPPO_SMOKE_REPORT.md`
- `results/validation/GATE6_HGS_SMOKE_REPORT.md`
- `results/validation/VALIDATION_REPAIR_LOG.md`
- `results/validation/VALIDATION_SUMMARY.md`

Generated metrics/checkpoints:

- `results/validation/baselines_gate4/*.csv`
- `results/validation/mappo_smoke/train_metrics.csv`
- `results/validation/mappo_smoke/mappo_checkpoint.pt`
- `results/validation/mappo_smoke/eval/mappo_episodes.csv`
- `results/validation/mappo_smoke/eval/mappo_summary.json`
- `results/validation/hgs_smoke/train_metrics.csv`
- `results/validation/hgs_smoke/hgs_checkpoint.pt`
- `results/validation/hgs_smoke/eval/hgs_marl_episodes.csv`
- `results/validation/hgs_smoke/eval/hgs_marl_summary.json`

## Tests Passed

Final broad test suite:

- 75 tests passed.
- No tests were deleted or skipped.
- Assertions were strengthened for validation diagnostics; no assertion was weakened.

## Metrics Generated

- Baseline CSVs for random, greedy coverage, greedy belief search, frontier search, and lawn mower.
- MAPPO training CSV with episode metrics plus finite update diagnostics.
- MAPPO evaluation CSV/JSON.
- HGS-MARL training CSV with episode metrics plus finite update diagnostics.
- HGS-MARL evaluation CSV/JSON.

## Blocking Issues

None.

## Remaining Risks

1. This run validates engineering health, deterministic behavior, smoke training, and metric/checkpoint plumbing. It does not validate final research performance.
2. The workspace lacks Git metadata, so future validation would benefit from running in a repository with version control.
3. Baseline CLI support is narrower than the preferred gate command; adding `--config`, `--num-seeds`, `--num-episodes`, and `--output-dir` aliases would reduce future command adaptation.
4. MAPPO and HGS-MARL smoke runs are short and not convergence tests.

## Recommended Next Step

Keep the validation gates in CI-like usage, then add a small CLI compatibility cleanup for baseline/training scripts before longer experiment runs.
