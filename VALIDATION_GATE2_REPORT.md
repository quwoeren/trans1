# Validation Gate 2 Report

Inspection date: 2026-04-28

Scope: environment invariant validation by deterministic random rollouts. No neural network training was run.

## Files Changed

| File | Change |
| --- | --- |
| `scripts/validate_env_invariants.py` | Added invariant validation CLI and reusable `run_invariant_validation` helper. |
| `tests/test_validate_env_invariants.py` | Added focused test for the validator API and summary shape. |
| `VALIDATION_GATE2_REPORT.md` | Added this report. |

## Validation Settings

The default script run covers the requested grid:

| Setting | Values |
| --- | --- |
| Map sizes | `20x20`, `40x40` |
| Number of agents | `2`, `4`, `6` |
| Number of targets | `3`, `10` |
| Episode length | `100` step cap |
| Seeds | `0`, `1`, `2`, `3`, `4` |

Total rollout settings: 60.

## Invariants Checked

The script asserts:

1. UAVs and targets initialize outside obstacle and no-fly cells.
2. `coverage_ratio` stays within `[0, 1]`.
3. `weighted_aoi` is finite and non-negative.
4. Belief-map values stay within `[0, 1]`.
5. Communication adjacency diagonal is zero.
6. `collision_count` and `no_fly_violation_count` are non-negative integers.
7. Per-agent action masks match candidate count and contain at least one valid action.
8. `info["metrics"]` contains the required environment metric keys used by current `get_metrics()`.
9. No NaN or inf appears in observations, rewards, state, or metrics.

## TDD Check

Focused test was added first and failed for the expected reason before implementation:

```text
ModuleNotFoundError: No module named 'scripts.validate_env_invariants'
```

After adding the script:

```powershell
python -m pytest tests/test_validate_env_invariants.py -q
```

Result:

```text
.                                                                        [100%]
```

## Full Test Suite

Command:

```powershell
python -m pytest -q
```

Result:

```text
........................................................................ [100%]
```

Collected/passing tests after adding the validator test: 72.

## Invariant Run

Command:

```powershell
python scripts/validate_env_invariants.py
```

Result:

```json
{
  "episode_length": 100,
  "failures": [],
  "status": "pass",
  "total_rollouts": 60,
  "total_steps": 5775
}
```

Final invariant status: pass.

`total_steps` is below the maximum possible 6000 because some episodes terminated before the 100-step cap after detecting all targets.

## Remaining Risks

1. This validation uses random valid high-level candidate actions, not learned policies.
2. The run validates finite values and invariant ranges, but it does not assess training convergence or policy quality.
3. The required metric key set follows the current environment metrics surface; metrics that `ENV_SPEC.md` lists as examples but are derived in evaluation code remain outside direct `get_metrics()` output.
4. Gazebo/PX4/ROS 2 integration remains out of scope for this gate and was not exercised.
