# Gate 6 HGS-MARL Smoke Training Report

Date: 2026-04-28

## Result

Pass after two minimal HGS-MARL pipeline repairs.

## CLI Adaptation

Preferred command requested:

```powershell
python scripts/train_hgs_marl.py --config configs/hgs_marl.yaml --env-config configs/env_urban.yaml --num-env-steps 10000 --seed 0 --output-dir results/validation/hgs_smoke
```

Current CLI supports `--config`, `--episodes`, `--metrics-path`, and now `--checkpoint-path`, so the smoke command used was:

```powershell
python scripts/train_hgs_marl.py --config configs/hgs_marl.yaml --episodes 5 --metrics-path results/validation/hgs_smoke/train_metrics.csv --checkpoint-path results/validation/hgs_smoke/hgs_checkpoint.pt
```

## Initial Findings

The first adapted training command completed and wrote CSV metrics, but HGS-MARL did not save a checkpoint and did not log finite training diagnostics for actor loss, critic loss, entropy, advantages, returns, or gradient norms.

## Classification

Checkpoint save/load gap and metric logging gap.

## Root Cause

`HGSMARLTrainer.train()` only wrote episode-level CSV metrics. It did not expose checkpoint output or training-update diagnostics needed by the smoke validation gate.

## Minimal Fix Applied

1. Added optional `checkpoint_path` to `HGSMARLConfig`.
2. Added HGS-MARL checkpoint writing with `policy_state_dict`, `critic_state_dict`, algorithm tag, and minimal config metadata.
3. Added `--checkpoint-path` to `scripts/train_hgs_marl.py`.
4. Added finite checks for policy logits, advantages, returns, losses, entropy, ratios, values, and gradient norms during graph-aware PPO updates.
5. Added compact update diagnostics to training CSV rows.
6. Added focused tests for checkpoint creation and diagnostic columns.

## Files Changed

| File | Change |
| --- | --- |
| `algorithms/hgs_marl/trainer.py` | Added optional checkpoint saving and finite update diagnostics. |
| `scripts/train_hgs_marl.py` | Added `--checkpoint-path` support. |
| `tests/test_hgs_policy_shapes.py` | Added checkpoint and diagnostic metric assertions. |
| `results/validation/GATE6_HGS_SMOKE_REPORT.md` | Added this report. |

## Rerun Results

Focused HGS tests:

```powershell
python -m pytest tests/test_hgs_policy_shapes.py -q
```

```text
......                                                                   [100%]
```

Training:

```text
episode=0 reward=-117.984 coverage=0.555 detected=1
episode=1 reward=-101.413 coverage=0.633 detected=1
episode=2 reward=-184.657 coverage=0.420 detected=1
episode=3 reward=-155.970 coverage=0.568 detected=0
episode=4 reward=-132.097 coverage=0.567 detected=1
```

Metrics file:

- `results/validation/hgs_smoke/train_metrics.csv`
- 5 rows
- finite values in all numeric columns
- columns include `actor_loss`, `critic_loss`, `entropy`, `advantage_mean`, `return_mean`, `actor_grad_norm`, and `critic_grad_norm`

Checkpoint:

- `results/validation/hgs_smoke/hgs_checkpoint.pt`
- loadable by `scripts/evaluate.py`

Evaluation:

```powershell
python scripts/evaluate.py --method hgs_marl --checkpoint results/validation/hgs_smoke/hgs_checkpoint.pt --num-seeds 1 --num-episodes 1 --output-dir results/validation/hgs_smoke/eval
```

```text
method=hgs_marl episodes=1 mean_return=-181.846 mean_coverage=0.460
csv=results\validation\hgs_smoke\eval\hgs_marl_episodes.csv
json=results\validation\hgs_smoke\eval\hgs_marl_summary.json
```

Relevant broader test:

```powershell
python -m pytest -q
```

```text
........................................................................ [ 96%]
...                                                                      [100%]
```

## Remaining Risks

This gate confirms HGS-MARL smoke-pipeline health, graph-policy shape tests, checkpoint save/load, masking tests, and finite update diagnostics. It does not claim HGS-MARL performance over baselines or convergence.
