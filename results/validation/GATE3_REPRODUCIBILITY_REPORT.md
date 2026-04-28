# Gate 3 Reproducibility Report

Date: 2026-04-28

## Result

Pass after adding the missing reproducibility validator.

## Initial Failure Summary

`scripts/validate_reproducibility.py` did not exist.

Focused test was added first and failed with:

```text
ModuleNotFoundError: No module named 'scripts.validate_reproducibility'
```

## Classification

Missing validation script.

## Root Cause

The repository had unit tests for deterministic map generation and communication packet loss, but no gate-level script that compared full seeded rollout traces across policies.

## Minimal Fix Applied

Added `scripts/validate_reproducibility.py` with:

- same-seed trace comparison for `random`, `greedy_coverage`, and `frontier_search`;
- different-seed trace comparison;
- explicit seeding for `random`, `numpy`, `torch`, and CUDA when available;
- initial map, UAV start, target position, coverage ratio, weighted AoI, detected target count, reward, and connectivity ratio trace comparison.

Added a focused test for the validator summary.

## Files Changed

| File | Change |
| --- | --- |
| `scripts/validate_reproducibility.py` | Added reproducibility validation CLI and helper API. |
| `tests/test_validate_reproducibility.py` | Added focused validator test. |
| `results/validation/GATE3_REPRODUCIBILITY_REPORT.md` | Added this report. |

## Rerun Results

Focused test:

```powershell
python -m pytest tests/test_validate_reproducibility.py -q
```

```text
.                                                                        [100%]
```

Gate command:

```powershell
python scripts/validate_reproducibility.py
```

```json
{
  "different_seed_check": "pass",
  "episode_length": 32,
  "failures": [],
  "same_seed_checks": {
    "frontier_search": "pass",
    "greedy_coverage": "pass",
    "random": "pass"
  },
  "seeds": [0, 1, 2, 3, 4],
  "status": "pass",
  "torch_seeded": true
}
```

Relevant broader test:

```powershell
python -m pytest -q
```

```text
........................................................................ [ 98%]
.                                                                        [100%]
```

## Remaining Risks

This validates deterministic rollout traces for representative non-learning policies. It does not prove deterministic gradient updates across every hardware/backend combination.
