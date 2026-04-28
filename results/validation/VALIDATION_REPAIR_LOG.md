# Validation Repair Log

Date: 2026-04-28

This log records engineering validation and repair only. It does not claim final research performance.

## Gate 0: Repository, Documentation, and API Inspection

| Field | Entry |
| --- | --- |
| Command run | `git status`; document reads; folder/doc checks; scope search; environment API search |
| Initial failure summary | None. `git status` reported that the workspace is not a Git repository, but this is an environment state, not a gate failure. |
| Root cause | Not applicable. |
| Files changed | `results/validation/GATE0_REPOSITORY_REPORT.md` |
| Minimal fix applied | No code repair. Wrote Gate 0 report. |
| Rerun result | Folder/doc/API/scope checks passed. |
| Remaining risks | No Git metadata is available for diff-based change isolation. |

## Gate 1: Unit Tests

| Field | Entry |
| --- | --- |
| Command run | `python -m pytest --collect-only -q`; `python -m pytest -q` |
| Initial failure summary | None. |
| Root cause | Not applicable. |
| Files changed | `results/validation/GATE1_UNIT_TEST_REPORT.md` |
| Minimal fix applied | No code repair. Wrote Gate 1 report. |
| Rerun result | 72 tests collected; full suite passed. |
| Remaining risks | Unit/smoke tests do not prove long training convergence. |

## Gate 2: Environment Invariants

| Field | Entry |
| --- | --- |
| Command run | `python scripts/validate_env_invariants.py` |
| Initial failure summary | Command passed, but validator coverage missed current Gate 2 requirements for `isolated_agents` and explicit belief entropy validation. |
| Root cause | Metrics logging and validator coverage gap: `CoverageSearchEnv.get_metrics()` did not expose isolated-agent count, and the invariant script did not compute belief entropy. |
| Files changed | `envs/coverage_search_env.py`; `scripts/validate_env_invariants.py`; `tests/test_validate_env_invariants.py`; `results/validation/GATE2_ENV_INVARIANT_REPORT.md` |
| Minimal fix applied | Added `isolated_agents` metric; added required metric check; added finite non-negative belief entropy invariant; added focused test assertions. |
| Rerun result | Focused validator test passed; invariant script passed with 60 rollouts and 5775 steps; full pytest suite passed. |
| Remaining risks | Random rollouts validate invariants, not policy quality. |

## Gate 3: Reproducibility

| Field | Entry |
| --- | --- |
| Command run | `python scripts/validate_reproducibility.py` |
| Initial failure summary | `scripts/validate_reproducibility.py` did not exist. |
| Root cause | Missing gate-level reproducibility validator. |
| Files changed | `scripts/validate_reproducibility.py`; `tests/test_validate_reproducibility.py`; `results/validation/GATE3_REPRODUCIBILITY_REPORT.md` |
| Minimal fix applied | Added deterministic rollout trace validator for random, greedy coverage, and frontier policies; added Python/NumPy/PyTorch/CUDA seeding helper; added focused test. |
| Rerun result | Same-seed checks passed; different-seed check passed; torch seed check passed; full pytest suite passed. |
| Remaining risks | Does not prove deterministic gradient updates across every hardware/backend combination. |

## Gate 4: Baseline Sanity

| Field | Entry |
| --- | --- |
| Command run | `python scripts/run_baselines.py --seeds 5 --max-steps 100 --results-dir results/validation/baselines_gate4` |
| Initial failure summary | None requiring code repair. GreedyBeliefSearch had lower final detected count than Random, but diagnostic first-detection timing satisfied the gate's alternate criterion. |
| Root cause | Not applicable for code repair. Current baseline CLI lacks the preferred `--config`, `--num-seeds`, `--num-episodes`, and `--output-dir` flags, so the command was adapted to existing CLI. |
| Files changed | `results/validation/GATE4_BASELINE_SANITY_REPORT.md`; generated baseline CSVs under `results/validation/baselines_gate4/` |
| Minimal fix applied | No code repair. Ran diagnostics for first detection and safety shield comparison. |
| Rerun result | Baseline CSVs finite; GreedyCoverage coverage exceeded Random; FrontierSearch non-trivial; safety shield reduced collision/no-fly violations in paired diagnostic. |
| Remaining risks | Baseline CLI could be improved for config and repeated episode support. |

## Gate 5: MAPPO Smoke Training

| Field | Entry |
| --- | --- |
| Command run | `python scripts/train_mappo.py --config configs/mappo.yaml --episodes 5 --metrics-path results/validation/mappo_smoke/train_metrics.csv --checkpoint-path results/validation/mappo_smoke/mappo_checkpoint.pt`; `python scripts/evaluate.py --method mappo --checkpoint results/validation/mappo_smoke/mappo_checkpoint.pt --num-seeds 1 --num-episodes 1 --output-dir results/validation/mappo_smoke/eval` |
| Initial failure summary | Initial smoke training completed but MAPPO had no checkpoint output and did not log/update-check finite actor loss, critic loss, entropy, advantages, returns, or gradient norms. |
| Root cause | `MAPPOTrainer` only wrote episode-level metrics. |
| Files changed | `algorithms/mappo/trainer.py`; `scripts/train_mappo.py`; `tests/test_mappo_shapes.py`; `results/validation/GATE5_MAPPO_SMOKE_REPORT.md`; generated MAPPO metrics/checkpoint/evaluation artifacts |
| Minimal fix applied | Added optional checkpoint path; saved actor/critic checkpoint; added CLI flag; added finite assertions and update diagnostics; added focused tests. |
| Rerun result | MAPPO smoke training passed; finite metrics verified; checkpoint saved and loaded by evaluation; full pytest suite passed. |
| Remaining risks | Smoke training does not claim MAPPO convergence or final performance. |

## Gate 6: HGS-MARL Smoke Training

| Field | Entry |
| --- | --- |
| Command run | `python scripts/train_hgs_marl.py --config configs/hgs_marl.yaml --episodes 5 --metrics-path results/validation/hgs_smoke/train_metrics.csv --checkpoint-path results/validation/hgs_smoke/hgs_checkpoint.pt`; `python scripts/evaluate.py --method hgs_marl --checkpoint results/validation/hgs_smoke/hgs_checkpoint.pt --num-seeds 1 --num-episodes 1 --output-dir results/validation/hgs_smoke/eval` |
| Initial failure summary | Initial smoke training completed but HGS-MARL had no checkpoint output and did not log/update-check finite actor loss, critic loss, entropy, advantages, returns, graph logits, or gradient norms. |
| Root cause | `HGSMARLTrainer` only wrote episode-level metrics. |
| Files changed | `algorithms/hgs_marl/trainer.py`; `scripts/train_hgs_marl.py`; `tests/test_hgs_policy_shapes.py`; `results/validation/GATE6_HGS_SMOKE_REPORT.md`; generated HGS metrics/checkpoint/evaluation artifacts |
| Minimal fix applied | Added optional checkpoint path; saved policy/critic checkpoint; added CLI flag; added finite assertions and update diagnostics including policy logits; added focused tests. |
| Rerun result | HGS-MARL smoke training passed; finite metrics verified; checkpoint saved and loaded by evaluation; full pytest suite passed. |
| Remaining risks | Smoke training does not claim HGS-MARL convergence or superiority over baselines. |
