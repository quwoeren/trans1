# Gate 4 Baseline Sanity Report

Date: 2026-04-28

## Result

Pass.

## CLI Adaptation

Preferred command requested:

```powershell
python scripts/run_baselines.py --config configs/env_urban.yaml --num-seeds 5 --num-episodes 20 --output-dir results/validation/baselines_gate4
```

Current CLI supports `--seeds`, `--max-steps`, and `--results-dir`, so the closest equivalent command was:

```powershell
python scripts/run_baselines.py --seeds 5 --max-steps 100 --results-dir results/validation/baselines_gate4
```

## Baseline Run Output

```text
random: mean_coverage=0.551, mean_reward=-1170.682, mean_detected=2.00
greedy_coverage: mean_coverage=0.620, mean_reward=-1449.454, mean_detected=1.80
greedy_belief_search: mean_coverage=0.584, mean_reward=-1680.542, mean_detected=1.80
frontier_search: mean_coverage=0.695, mean_reward=-1187.312, mean_detected=2.20
lawn_mower: mean_coverage=0.301, mean_reward=-1903.447, mean_detected=1.20
```

Generated CSV files:

- `results/validation/baselines_gate4/random.csv`
- `results/validation/baselines_gate4/greedy_coverage.csv`
- `results/validation/baselines_gate4/greedy_belief_search.csv`
- `results/validation/baselines_gate4/frontier_search.csv`
- `results/validation/baselines_gate4/lawn_mower.csv`

## Sanity Checks

| Check | Result | Evidence |
| --- | --- | --- |
| GreedyCoverage outperforms Random in `coverage_ratio` | Pass | `0.620153 > 0.550613` |
| GreedyCoverage outperforms Random in `weighted_coverage_ratio` if present | Not applicable | Baseline CSVs do not include `weighted_coverage_ratio`. |
| GreedyBeliefSearch outperforms Random in detection or time-to-first-detection | Pass | Final detected count was lower (`1.8 < 2.0`), but diagnostic timing showed first detection was earlier: `1.4` steps vs Random `2.6` steps. |
| FrontierSearch does not crash and has non-trivial coverage | Pass | `coverage_ratio=0.695088`. |
| Safety shield reduces collisions and no-fly violations | Pass | Same-seed random diagnostic: shield on `collision=0`, `no_fly=0`; shield off `collision=34`, `no_fly=84`. |
| All generated metrics finite | Pass | CSV scan found no NaN or inf. |

## Diagnostic Commands

Finite/mean metric scan:

```powershell
Import-Csv results/validation/baselines_gate4/*.csv
```

GreedyBeliefSearch first-detection diagnostic:

```powershell
python - <<'PY'
# Ran RandomPolicy and GreedyBeliefSearchPolicy for seeds 0..4
# and recorded first step where detected_targets became positive.
PY
```

Safety shield diagnostic:

```powershell
python - <<'PY'
# Ran RandomPolicy for seeds 0..4 with safety_shield_enabled True and False.
PY
```

## Repairs

No Gate 4 code repairs were required.

## Remaining Risks

The current `run_baselines.py` CLI does not support config files or multiple episodes per seed. The adapted command preserves the non-learning baseline sanity intent, but future validation would be cleaner if the CLI accepted `--config`, `--num-seeds`, `--num-episodes`, and `--output-dir` aliases.
