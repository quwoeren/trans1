# Gate 1 Unit Test Report

Date: 2026-04-28

## Result

Pass.

## Commands Run

```powershell
python -m pytest --collect-only -q
python -m pytest -q
```

## Collection Result

Pytest collected 72 tests across 18 test files:

| Test file | Collected |
| --- | ---: |
| `tests/test_baselines.py` | 4 |
| `tests/test_candidate_generator.py` | 6 |
| `tests/test_comm_model.py` | 5 |
| `tests/test_coverage_age.py` | 4 |
| `tests/test_coverage_search_env.py` | 4 |
| `tests/test_gazebo_bridge_imports.py` | 5 |
| `tests/test_graph_encoder.py` | 5 |
| `tests/test_hgs_policy_shapes.py` | 5 |
| `tests/test_map_generator.py` | 4 |
| `tests/test_mappo_shapes.py` | 4 |
| `tests/test_plot_results.py` | 3 |
| `tests/test_run_ablation.py` | 3 |
| `tests/test_run_robustness.py` | 3 |
| `tests/test_safety_ablation.py` | 4 |
| `tests/test_safety_model.py` | 5 |
| `tests/test_target_detection.py` | 4 |
| `tests/test_unified_evaluate.py` | 3 |
| `tests/test_validate_env_invariants.py` | 1 |

## Full Test Result

```text
........................................................................ [100%]
```

All 72 collected tests passed.

## Failed Tests Before Fixes

None.

## Repairs

No Gate 1 repairs were required.

## Coverage Areas Present

The current tests cover map generation, coverage/age update, target detection, communication model, safety model, candidate generation, environment reset/step, reward components, MAPPO shapes/training smoke, HGS graph/policy shapes/training smoke, evaluation, baselines, ablation, robustness, plotting, and environment invariant validator API.

## Remaining Risks

The unit and smoke suite does not establish long training stability or final research performance.
