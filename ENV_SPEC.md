# Environment Specification

## Purpose

The environment is a fast 2D/2.5D multi-UAV simulator for integrated persistent coverage and target search.
It should support many random seeds, ablations, and robustness experiments before any Gazebo validation.

## Required API

```python
reset(seed=None) -> obs, state, info
step(actions) -> obs, state, reward, terminated, truncated, info
get_obs(agent_id)
get_state()
get_avail_actions(agent_id)
get_comm_graph()
get_metrics()
```

## API Semantics

- `obs`: per-agent decentralized observations.
- `state`: centralized global state for training and evaluation.
- `actions`: one high-level candidate subgoal selection per UAV.
- `reward`: team reward unless an algorithm explicitly needs decomposed diagnostics.
- `terminated`: true when the episode reaches a terminal success or failure condition.
- `truncated`: true when the episode stops because of a time limit or external cap.
- `info`: debug and diagnostic fields that are not required by policies.

## Environment Features

The simulator should model:

- partial observability through local sensing ranges;
- limited communication through a dynamic communication graph;
- packet loss on communication links;
- no-fly zones and static obstacles;
- UAV-UAV safety distance constraints;
- a `safety_shield_enabled` ablation switch;
- age-aware persistent coverage;
- target belief maps;
- candidate subgoal generation and action masks;
- centralized state for CTDE algorithms.

When `safety_shield_enabled=True`, unsafe selected candidate actions are
projected to the nearest safe candidate and `safety_interventions` increases.
When `safety_shield_enabled=False`, no-fly and UAV proximity violations may be
executed when the grid move is otherwise possible, and the resulting violations
are counted and penalized.

## Metrics

`get_metrics()` should expose episode and step metrics such as:

- mean and maximum coverage age;
- covered area ratio;
- target detection count and detection latency;
- collision, near-miss, obstacle, and no-fly-zone violations;
- safety interventions;
- mission success;
- communication graph connectivity;
- packet delivery ratio;
- total reward and episode length.

## Phase 1 Exclusions

Phase 1 does not include LLM modules, GACG modules, direct Gazebo training, or image-based learning.
Gazebo/PX4/ROS 2 integration is a later validation layer, not the primary training environment.
