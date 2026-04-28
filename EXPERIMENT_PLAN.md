# Experiment Plan

## Phase 0: Repository Scaffold

Create the repository structure, project documentation, environment API contract, algorithm roadmap, and minimal dependency metadata.
Do not implement simulator or algorithm logic in this phase.

## Phase 1: Lightweight Simulator

Implement a fast 2D/2.5D environment with seeded reset, candidate subgoal actions, partial observations, communication constraints, packet loss, no-fly zones, obstacle checks, safety-distance checks, target belief maps, and age-aware coverage metrics.

Expected checks:

- unit tests for map state, observations, communication graph, action masks, and metrics;
- smoke test with a short random-policy episode;
- CSV or JSON metrics output.

## Phase 2: Baselines

Add random, greedy coverage, greedy search, and communication-aware heuristic baselines.
Each baseline must run through the same evaluation interface and save comparable metrics.

## Phase 3: MAPPO

Implement MAPPO with centralized training and decentralized execution.
Run seed-controlled experiments against all baselines.

## Phase 4: Graph-Safe Hierarchical MARL

Add graph-based coordination, safety-aware candidate filtering or penalties, and hierarchical subgoal selection.
Run ablations for graph coordination, communication radius, packet loss, safety terms, and target-belief weighting.

## Phase 5: Validation

After the lightweight simulator and algorithms are stable, add Gazebo/PX4/ROS 2 validation for selected trained policies.
Do not use Gazebo as the main training environment.

## Phase 1 Out-of-Scope Items

LLM modules, GACG modules, direct Gazebo training, and image-based learning are excluded from Phase 1.

