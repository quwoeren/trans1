# Gate 2 Environment Invariant Report

Date: 2026-04-28

## Result

Pass after one validation-coverage repair.

## Command Run

```powershell
python scripts/validate_env_invariants.py
```

## Initial Result

The command completed successfully:

```json
{
  "episode_length": 100,
  "failures": [],
  "status": "pass",
  "total_rollouts": 60,
  "total_steps": 5775
}
```

However, comparing the script to the Gate 2 checklist found a validation coverage gap:

- `info["metrics"]` was not required to contain `isolated_agents`.
- belief entropy was not explicitly checked for finite non-negative values.

## Classification

Missing metric / metrics logging and invariant validator coverage gap.

## Root Cause

`CoverageSearchEnv.get_metrics()` exposed communication connectivity but not the isolated-agent count already present in `CommunicationGraph`. The invariant script also checked belief values but did not compute and validate belief entropy.

## Minimal Fix Applied

1. Added `isolated_agents` to `CoverageSearchEnv.get_metrics()`.
2. Added `isolated_agents` to `scripts/validate_env_invariants.py` required metric keys.
3. Added explicit `compute_belief_entropy(...)` validation for finite non-negative belief entropy.
4. Updated the focused validator test to assert that the new required metric and checked invariant are declared.

## Files Changed

| File | Change |
| --- | --- |
| `envs/coverage_search_env.py` | Added `isolated_agents` metric from `self.comm_graph.num_isolated_uavs`. |
| `scripts/validate_env_invariants.py` | Added `isolated_agents` required metric and belief entropy invariant check. |
| `tests/test_validate_env_invariants.py` | Added focused assertions for Gate 2 checklist coverage. |
| `results/validation/GATE2_ENV_INVARIANT_REPORT.md` | Added this report. |

## Rerun Results

Focused test:

```powershell
python -m pytest tests/test_validate_env_invariants.py -q
```

```text
.                                                                        [100%]
```

Gate command:

```powershell
python scripts/validate_env_invariants.py
```

```json
{
  "episode_length": 100,
  "failures": [],
  "status": "pass",
  "total_rollouts": 60,
  "total_steps": 5775
}
```

Relevant broader test:

```powershell
python -m pytest -q
```

```text
........................................................................ [100%]
```

## Remaining Risks

Random rollout validation checks invariants and finite values, not policy quality or long-horizon training stability. Some episodes terminate before 100 steps after all targets are detected, which is expected behavior.
