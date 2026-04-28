# Gate 5 MAPPO Smoke Training Report

Date: 2026-04-28

## Result

Pass after two minimal MAPPO pipeline repairs.

## CLI Adaptation

Preferred command requested:

```powershell
python scripts/train_mappo.py --config configs/mappo.yaml --env-config configs/env_urban.yaml --num-env-steps 10000 --seed 0 --output-dir results/validation/mappo_smoke
```

Current CLI supports `--config`, `--episodes`, `--metrics-path`, and now `--checkpoint-path`, so the smoke command used was:

```powershell
python scripts/train_mappo.py --config configs/mappo.yaml --episodes 5 --metrics-path results/validation/mappo_smoke/train_metrics.csv --checkpoint-path results/validation/mappo_smoke/mappo_checkpoint.pt
```

## Initial Findings

The first adapted training command completed and wrote CSV metrics, but MAPPO did not save a checkpoint and did not log finite training diagnostics for actor loss, critic loss, entropy, advantages, returns, or gradient norms.

## Classification

Checkpoint save/load gap and metric logging gap.

## Root Cause

`MAPPOTrainer.train()` only wrote episode-level CSV metrics. It did not expose checkpoint output or training-update diagnostics needed by the smoke validation gate.

## Minimal Fix Applied

1. Added optional `checkpoint_path` to `MAPPOConfig`.
2. Added MAPPO checkpoint writing with `actor_state_dict`, `critic_state_dict`, algorithm tag, and minimal config metadata.
3. Added `--checkpoint-path` to `scripts/train_mappo.py`.
4. Added finite checks for advantages, returns, losses, entropy, ratios, values, and gradient norms during PPO updates.
5. Added compact update diagnostics to training CSV rows.
6. Added focused tests for checkpoint creation and diagnostic columns.

## Files Changed

| File | Change |
| --- | --- |
| `algorithms/mappo/trainer.py` | Added optional checkpoint saving and finite update diagnostics. |
| `scripts/train_mappo.py` | Added `--checkpoint-path` support. |
| `tests/test_mappo_shapes.py` | Added checkpoint and diagnostic metric assertions. |
| `results/validation/GATE5_MAPPO_SMOKE_REPORT.md` | Added this report. |

## Rerun Results

Focused MAPPO tests:

```powershell
python -m pytest tests/test_mappo_shapes.py -q
```

```text
.....                                                                    [100%]
```

Training:

```text
episode=0 reward=-173.874 coverage=0.409 detected=0
episode=1 reward=-95.094 coverage=0.683 detected=1
episode=2 reward=-167.137 coverage=0.464 detected=1
episode=3 reward=-124.918 coverage=0.604 detected=0
episode=4 reward=-155.663 coverage=0.485 detected=1
```

Metrics file:

- `results/validation/mappo_smoke/train_metrics.csv`
- 5 rows
- finite values in all numeric columns
- columns include `actor_loss`, `critic_loss`, `entropy`, `advantage_mean`, `return_mean`, `actor_grad_norm`, and `critic_grad_norm`

Checkpoint:

- `results/validation/mappo_smoke/mappo_checkpoint.pt`
- loadable by `scripts/evaluate.py`

Evaluation:

```powershell
python scripts/evaluate.py --method mappo --checkpoint results/validation/mappo_smoke/mappo_checkpoint.pt --num-seeds 1 --num-episodes 1 --output-dir results/validation/mappo_smoke/eval
```

```text
method=mappo episodes=1 mean_return=-95.777 mean_coverage=0.584
csv=results\validation\mappo_smoke\eval\mappo_episodes.csv
json=results\validation\mappo_smoke\eval\mappo_summary.json
```

Relevant broader test:

```powershell
python -m pytest -q
```

```text
........................................................................ [ 97%]
..                                                                       [100%]
```

## Remaining Risks

This gate confirms MAPPO smoke-pipeline health, checkpoint save/load, masking tests, and finite update diagnostics. It does not claim learned performance or convergence.
