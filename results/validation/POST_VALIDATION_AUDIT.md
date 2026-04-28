# Post-Validation Scientific Audit

Date: 2026-04-28

Mode: audit-only. No code, feature, or training changes were made for this audit.

## 1. Repository Status

| Item | Status |
| --- | --- |
| Current branch | Unavailable. `git status` failed because this workspace is not a Git repository. |
| `git status` | `fatal: not a git repository (or any of the parent directories): .git` |
| `git diff --stat` | Unavailable for the same reason; Git printed `Not a git repository` usage output. |
| Uncommitted files | Cannot be determined with Git metadata. |
| Changed files | Derived from `results/validation/VALIDATION_SUMMARY.md`, not from Git. |

Files changed during validation, per summary:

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

Public API impact:

- Environment method signatures stayed unchanged: `reset`, `step`, `get_obs`, `get_state`, `get_avail_actions`, `get_comm_graph`, and `get_metrics`.
- `get_metrics()` was extended with `isolated_agents`; this is additive and aligns with communication diagnostics.
- MAPPO/HGS trainer configs and CLIs were extended with optional checkpoint paths. This is additive.

## 2. Gate Summary

| Gate | Status | Fixes | Tests Added/Modified | Assertions Weakened |
| --- | --- | --- | --- | --- |
| Gate 0 | Pass | None; report only. | None. | No. |
| Gate 1 | Pass | None; report only. | None. | No. |
| Gate 2 | Pass | Added `isolated_agents` metric and belief entropy invariant coverage. | Modified `tests/test_validate_env_invariants.py`. | No; assertions were strengthened. |
| Gate 3 | Pass | Added missing reproducibility validator. | Added `tests/test_validate_reproducibility.py`. | No. |
| Gate 4 | Pass | None; adapted CLI and ran diagnostics. | None. | No. |
| Gate 5 | Pass | Added MAPPO checkpointing and finite update diagnostics. | Modified `tests/test_mappo_shapes.py`. | No; assertions were strengthened. |
| Gate 6 | Pass | Added HGS-MARL checkpointing and finite update diagnostics. | Modified `tests/test_hgs_policy_shapes.py`. | No; assertions were strengthened. |

Final broad verification from the validation summary:

```text
python -m pytest -q
........................................................................ [ 96%]
...                                                                      [100%]
```

Final test count: 75 passed.

## 3. Environment Scientific Sanity

| Component | Audit Status |
| --- | --- |
| Map generation | Seeded map generation is tested; Gate 2 checked 60 random rollout settings for valid UAV/target initialization outside obstacles/no-fly zones. |
| Coverage map | Coverage ratio is bounded in `[0, 1]`; coverage and age tests exist; baseline and smoke logs contain finite coverage metrics. |
| Age map | Age update tests exist; weighted AoI is finite/non-negative in invariant validation. Mean/max age are derived in evaluation logs. |
| Belief map | Belief values stay in `[0, 1]`; Gate 2 now explicitly checks finite non-negative belief entropy. |
| Communication graph | Pairwise connectivity, packet loss determinism, zero diagonal, and isolated-agent handling are tested. `isolated_agents` is now logged. |
| Safety shield | Unit tests cover shield behavior; Gate 4 diagnostic showed shield-on random rollouts had 0 collision/no-fly violations versus 34 collisions and 84 no-fly violations with shield disabled. |
| Candidate subgoals | Candidate masks and safety filtering are tested. Actions remain high-level candidate subgoal indices. |
| Metrics logging | Training/evaluation/baseline outputs are CSV/JSON. MAPPO/HGS logs now include finite loss, entropy, return, advantage, and gradient diagnostics. |

Environment readiness: suitable for small-scale diagnostic experiments, with the caveat that candidate generation is a strong heuristic layer and should be ablated.

## 4. Baseline Sanity

Baseline command used:

```powershell
python scripts/run_baselines.py --seeds 5 --max-steps 100 --results-dir results/validation/baselines_gate4
```

Mean metrics over 5 seeds:

| Baseline | Return | Coverage | Weighted AoI | Detected Targets | Collisions | No-Fly | Safety Interventions | Connectivity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | -1170.682 | 0.551 | 20054.8 | 2.00 | 0 | 0 | 9.4 | 0.933 |
| GreedyCoverage | -1449.454 | 0.620 | 22658.0 | 1.80 | 0 | 0 | 114.6 | 0.867 |
| GreedyBeliefSearch | -1680.542 | 0.584 | 25714.0 | 1.80 | 0 | 0 | 156.8 | 0.967 |
| FrontierSearch | -1187.312 | 0.695 | 18944.6 | 2.20 | 0 | 0 | 69.8 | 0.867 |
| LawnMower | -1903.447 | 0.301 | 30452.2 | 1.20 | 0 | 0 | 0.0 | 0.400 |

Ordering checks:

- GreedyCoverage > Random in coverage: yes, `0.620 > 0.551`.
- GreedyBeliefSearch > Random in final detected targets: no, `1.80 < 2.00`.
- GreedyBeliefSearch did outperform Random in time-to-first-detection diagnostic from Gate 4: `1.4` steps versus `2.6` steps.
- Safety shield reduces violations: yes in paired diagnostic, shield on `collision=0`, `no_fly=0`; shield off `collision=34`, `no_fly=84`.

Baseline audit: acceptable for diagnostics, but GreedyBeliefSearch is not consistently better than Random on final target count in the current small sample.

## 5. MAPPO Smoke Status

Training log: `results/validation/mappo_smoke/train_metrics.csv`

| Metric | Min | Max | Final |
| --- | ---: | ---: | ---: |
| Reward | -173.873872 | -95.094266 | -155.662580 |
| Actor loss | -0.001554 | -0.000026 | -0.000840 |
| Critic loss | 2986.958130 | 6943.018962 | 6120.419352 |
| Entropy | 2.069067 | 2.074419 | 2.069222 |
| Advantage mean | 0.000000 | 0.000000 | ~0 |
| Return mean | -81.086876 | -49.042805 | -78.671150 |
| Actor grad norm | 1.021109 | 1.614524 | 1.598123 |
| Critic grad norm | 274.702774 | 681.777613 | 540.628225 |
| Coverage ratio | 0.408759 | 0.683453 | 0.485075 |
| Detected targets | 0 | 1 | 1 |

NaN/inf status: none detected in the CSV scan; trainer now asserts finite losses, returns, advantages, ratios, values, and gradient norms.

Checkpoint path:

- `results/validation/mappo_smoke/mappo_checkpoint.pt`

Evaluation summary:

- `mean_episode_return`: `-95.776682`
- `mean_coverage_ratio`: `0.583942`
- `mean_detected_targets`: `2.0`
- `mean_target_detection_rate`: `1.0`
- `mean_time_to_first_detection`: `17.0`
- `mean_safety_interventions`: `1.0`
- `mean_collision_count`: `0.0`
- `mean_no_fly_violation_count`: `0.0`

Instability notes:

- No numerical instability was observed.
- Critic losses and critic gradient norms are large relative to actor loss, suggesting reward/return scale should be monitored before longer training.

## 6. HGS-MARL Smoke Status

Training log: `results/validation/hgs_smoke/train_metrics.csv`

| Metric | Min | Max | Final |
| --- | ---: | ---: | ---: |
| Reward | -184.657019 | -101.413472 | -132.097283 |
| Actor loss | -0.001584 | -0.000048 | -0.000292 |
| Critic loss | 1462.675903 | 3810.075439 | 1984.989014 |
| Entropy | 2.075165 | 2.079065 | 2.077702 |
| Advantage mean | 0.000000 | 0.000000 | ~0 |
| Return mean | -58.999268 | -33.013908 | -45.022800 |
| Actor grad norm | 0.143367 | 0.195004 | 0.173952 |
| Critic grad norm | 245.122948 | 495.955994 | 245.122948 |
| Coverage ratio | 0.420290 | 0.633094 | 0.567164 |
| Detected targets | 0 | 1 | 1 |

Graph encoder diagnostics:

- Unit tests assert HGS policy logits change when physical adjacency changes.
- Graph encoder tests cover non-neighbor masking and finite isolated-agent embeddings.
- The policy uses `graph_embeddings` as `graph_context` concatenated with candidate embeddings before scoring.
- Trainer now checks finite policy logits during updates.
- There is no persistent graph-embedding activation log in the CSV; diagnostics are test-level and finite-logit-level.

Checkpoint path:

- `results/validation/hgs_smoke/hgs_checkpoint.pt`

Evaluation summary:

- `mean_episode_return`: `-181.845705`
- `mean_coverage_ratio`: `0.459854`
- `mean_detected_targets`: `0.0`
- `mean_target_detection_rate`: `0.0`
- `mean_time_to_first_detection`: `-1.0`
- `mean_safety_interventions`: `9.0`
- `mean_collision_count`: `0.0`
- `mean_no_fly_violation_count`: `0.0`

Instability notes:

- No numerical instability was observed.
- The one-episode evaluation failed to detect targets and had more safety interventions than MAPPO. This is not a performance conclusion, but it is a diagnostic warning for HGS policy initialization/training length.

## 7. Scientific Risks

1. Reward leakage: centralized critic includes global state, which is expected for CTDE, but evaluation should ensure decentralized actors never receive hidden target positions. The MAPPO/HGS actors use observations/candidate features, not `get_state()`.
2. Baseline hidden information: baseline policies read `candidate_features`; they do not directly read global target positions. However, candidate features are generated by the environment from team-level coverage, age, belief, and priority maps, which can make all policies benefit from a strong shared heuristic layer.
3. Candidate generator too strong: candidate generation ranks cells using coverage, age, belief, priority, distance, and safety. This may dominate learning differences, especially in small maps.
4. Safety shield hiding policy behavior: shield enabled eliminates many violations. Report both shield-on and shield-off safety metrics in diagnostics so poor raw action choices are visible.
5. All methods benefit from heuristic candidates: because every method chooses among curated subgoals, comparisons are partly comparisons of candidate scoring plus policy selection, not unconstrained planning.
6. HGS-MARL graph usage: code and tests show graph embeddings affect logits, but small smoke metrics do not prove meaningful learned graph coordination. Add ablations for full, none, and physical communication graphs.
7. Graph encoder output ignored risk: current policy concatenates graph context into the action head, so it is not structurally ignored. Still, no learned sensitivity metric is logged.
8. Action masks may make task easier: masks and safety shield prevent invalid choices. This is appropriate for safety-constrained candidate actions, but mask density and intervention rates should be logged in experiments.
9. Reward scale imbalance: critic losses and gradient norms are large; weighted AoI and coverage/repeated penalties can dominate. Reward component distributions should be logged over diagnostic runs.
10. Baseline ordering is mixed: GreedyCoverage beats Random in coverage, but GreedyBeliefSearch does not beat Random in final detected targets over the 5-seed Gate 4 sample.
11. Single-episode neural evaluations are too weak: MAPPO and HGS evaluation summaries each use one seed and one episode; these are only smoke checks.
12. Git-free workspace: without Git metadata, branch, diff, and uncommitted-file audit are not reliable.

## 8. Recommended Next Step

Recommendation: ready for small-scale diagnostic experiments, not ready for final research claims.

Run a constrained diagnostic matrix before any longer training:

1. 5-10 seeds each for Random, GreedyCoverage, GreedyBeliefSearch, FrontierSearch, MAPPO smoke, and HGS-MARL smoke.
2. Log reward components, action-mask valid fraction, safety interventions, and shield-on/off safety metrics.
3. Run HGS graph ablations: physical graph, full graph, no graph/self-only.
4. Add candidate-generator ablations: normal heuristic candidates versus weaker/random candidate pools.
5. Compare target-search metrics using both final detected targets and time-to-first-detection.

Proceed only with "small-scale diagnostics" framing until these ablations show stable trends.
