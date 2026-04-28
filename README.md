# HGS-MARL Multi-UAV Research Codebase

This repository is the starting point for a lightweight multi-UAV MARL codebase for:

"Hierarchical Graph-Safe Multi-Agent Reinforcement Learning for Integrated Persistent Coverage and Target Search under Communication Constraints."

The research goal is to study persistent coverage and target search with partial observability, constrained communication, packet loss, no-fly zones, obstacle avoidance, UAV-UAV safety distance, age-aware coverage, target belief maps, candidate subgoal selection, graph-based coordination, and MAPPO-style centralized training with decentralized execution.

## Current Status

The lightweight Phase 1 codebase now includes the grid simulator modules,
non-learning baselines, a minimal MAPPO baseline, a physical graph encoder, and
an initial HGS-MARL policy/trainer for discrete candidate subgoal actions.

## Roadmap

1. Phase 0: repository scaffold, documentation, and project contracts.
2. Phase 1: fast 2D/2.5D simulator with explicit seeds and metrics.
3. Phase 2: random and heuristic baselines.
4. Phase 3: MAPPO centralized training with decentralized execution.
5. Phase 4: hierarchical graph-safe MARL policy and ablations.
6. Phase 5: Gazebo/PX4/ROS 2 validation for selected policies.

Phase 1 is simulator-first.
LLM modules, GACG modules, direct Gazebo training, and image-based visual learning are out of scope.

## Repository Layout

```text
envs/          Lightweight simulator modules.
algorithms/    MAPPO and graph-safe MARL implementations.
baselines/     Random and heuristic policies.
configs/       Experiment, environment, training, and evaluation configs.
scripts/       Training, evaluation, and utility entry points.
tests/         Unit and smoke tests.
results/       Generated metrics and run artifacts.
```

## Environment Contract

The simulator will expose:

```python
reset(seed=None) -> obs, state, info
step(actions) -> obs, state, reward, terminated, truncated, info
get_obs(agent_id)
get_state()
get_avail_actions(agent_id)
get_comm_graph()
get_metrics()
```

Actions are high-level candidate subgoal selections, not low-level motor commands.

## Dependencies

Runtime dependencies are intentionally small:

- `numpy` for simulator and baseline logic.
- `torch` for MAPPO and HGS-MARL policy/training modules.

Future phases should add only dependencies required for tested simulator,
training, or evaluation code.

## Common Commands

```bash
pytest tests/
python scripts/run_baselines.py
python scripts/train_mappo.py --episodes 5
python scripts/train_hgs_marl.py --episodes 5
python scripts/evaluate.py --method random --num-seeds 5 --num-episodes 1 --output-dir results/evaluation/random
python scripts/evaluate.py --method hgs_marl --num-seeds 1 --num-episodes 1 --output-dir results/evaluation/hgs_marl
python scripts/evaluate.py --compare-ablation --episodes 1
python scripts/run_ablation.py --num-seeds 1 --num-episodes 1 --output-dir results/ablation
python scripts/run_robustness.py --quick --methods random,greedy_coverage --num-seeds 1 --num-episodes 1 --output-dir results/robustness
python scripts/plot_results.py --inputs results/baselines --output-dir results/figures --figure-set comparison
```

Unified evaluation writes per-episode CSV metrics and aggregate JSON summaries.
Safety shield ablations use `safety_shield_enabled` in the environment config.
The evaluator supports `random`, `greedy_coverage`, `frontier_search`,
`lawn_mower`, `mappo`, and `hgs_marl`.

## Reproducibility Rules

- Use explicit seeds for all randomness.
- Keep experiment parameters in `configs/`.
- Save training and evaluation metrics as CSV or JSON.
- Add or update tests before implementing major modules.
- Keep the lightweight simulator as the primary training environment.
