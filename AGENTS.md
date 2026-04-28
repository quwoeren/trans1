# AGENTS.md

## Project Goal

This repository implements the first multi-UAV paper:

"Hierarchical Graph-Safe Multi-Agent Reinforcement Learning for Integrated Persistent Coverage and Target Search under Communication Constraints."

The goal is to build a lightweight, reproducible multi-UAV MARL research codebase before adding Gazebo validation.

The core task is persistent coverage and target search with partial observability, limited communication, packet loss, no-fly zones, obstacle avoidance, UAV-UAV safety distance, age-aware coverage, target belief maps, candidate subgoal selection, graph-based coordination, and MAPPO-style centralized training with decentralized execution.

Do not implement LLM modules.
Do not implement GACG modules.
Do not train directly in Gazebo.
Do not add unnecessary visual perception or image-based learning.

## Phase Scope

Phase 1 focuses on a fast 2D/2.5D simulator, reproducible experiments, baseline policies, MAPPO, and then graph-safe hierarchical MARL.
Gazebo, PX4, and ROS 2 are reserved for later validation only.
LLM modules, GACG modules, and Gazebo training are out of scope for Phase 1.

## Engineering Principles

1. Keep environment, algorithms, baselines, and evaluation scripts separate.
2. All major modules must have unit tests.
3. All randomness must be controlled by explicit seeds.
4. Every training and evaluation script must save metrics as CSV or JSON.
5. Do not hard-code experiment parameters inside algorithms; use config files.
6. Prefer simple, testable implementations over large monolithic code.
7. Write clear docstrings for public classes and functions.
8. Avoid unnecessary dependencies.
9. When implementing a new module, first add or update tests.
10. Keep action semantics high level: actions select candidate subgoals, not low-level motor commands.

## Repository Boundaries

- `envs/`: simulator environments and environment utilities.
- `algorithms/`: learning algorithms, including MAPPO and later graph-safe hierarchical MARL.
- `baselines/`: non-learning and simple learning baselines.
- `configs/`: experiment, environment, training, and evaluation configuration files.
- `scripts/`: command-line entry points for training, evaluation, and data generation.
- `tests/`: unit and smoke tests.
- `results/`: generated metrics, summaries, and run artifacts.

## Definition of Done

A coding task is done only when:

- the requested files are implemented;
- relevant unit tests pass;
- a small smoke test can run when applicable;
- metrics are logged for training or evaluation scripts;
- README or spec files are updated if behavior changed;
- changed files and verification commands are summarized.

## Validation and Repair Protocol

When asked to validate the project, follow this loop:

1. Run the requested validation command.
2. If it passes, record the result and continue.
3. If it fails:
   - summarize the failure,
   - identify the root cause,
   - apply the smallest possible fix,
   - rerun the failing command,
   - then rerun the relevant broader test.
4. Do not delete or skip tests to pass validation.
5. Do not weaken assertions unless the original assertion is incorrect; justify any test change.
6. Do not introduce new research scope such as LLM, GACG, or Gazebo training.
7. Keep a repair log under results/validation/.
8. Stop after three failed repair attempts on the same gate and report a blocking issue.

Allowed fixes:
- environment logic,
- shape mismatch,
- seed handling,
- metric logging,
- action masking,
- safety shield behavior,
- baseline implementation,
- checkpoint save/load,
- config/CLI consistency.

Disallowed fixes:
- deleting tests,
- hiding errors,
- changing metrics to make results look better,
- using global target positions in local policies,
- adding out-of-scope modules,
- rewriting large modules without justification.
