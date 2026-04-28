# Algorithm Specification

## Purpose

This file defines the staged algorithm plan and the current lightweight
implementations used for Phase 1 experiments.

## Baselines

Initial baselines should be simple, reproducible, and useful for debugging:

- random valid subgoal selection;
- greedy coverage-age reduction;
- greedy target-belief search;
- frontier-oriented search;
- lawn-mower sweeping over assigned regions.

## MAPPO Stage

MAPPO is the first learning algorithm target.
The minimal implementation uses centralized training with decentralized execution:

- decentralized actor using each UAV observation;
- centralized critic using global state;
- action masks from `get_avail_actions(agent_id)`;
- explicit seeds for all randomness;
- CSV or JSON metrics for every training and evaluation run.

## Graph-Safe Hierarchical MARL Stage

The graph-safe hierarchical method should build on the simulator and MAPPO baseline:

- candidate subgoal action space;
- local map, self-state, and candidate feature encoders;
- communication graph encoder over the physical communication graph;
- safety-aware masking or penalties for no-fly zones, obstacles, and UAV-UAV distance;
- age-aware coverage and target-belief objectives;
- ablations that isolate graph coordination and safety components.

The initial HGS-MARL policy combines a local map encoder, candidate encoder,
self-state encoder, masked graph attention over physical communication links,
candidate scoring, and action masking. It does not include group-aware modules
or GACG.

## Configuration Rules

Experiment parameters belong in config files, not inside algorithm classes.
Algorithms should receive environment dimensions, reward weights, network sizes, rollout lengths, seeds, and logging paths through structured configuration.

## Phase 1 Exclusions

LLM modules, GACG modules, direct Gazebo training, and image-based perception are out of scope for Phase 1.
