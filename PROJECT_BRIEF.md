# Project Brief

## Research Goal

This project builds a lightweight research codebase for hierarchical graph-safe multi-agent reinforcement learning in multi-UAV persistent coverage and target search.
The intended paper studies how UAV teams can coordinate under partial observability, constrained communication, packet loss, no-fly zones, obstacle constraints, and safety-distance requirements.

## Core Problem

Each UAV observes only local map and teammate information.
The team must repeatedly cover an operating area while maintaining a target belief map and searching for uncertain targets.
Actions are high-level candidate subgoal selections, not low-level velocity or motor commands.

## Method Roadmap

1. Build a fast 2D/2.5D simulator for persistent coverage and target search.
2. Add reproducible baselines and evaluation scripts.
3. Implement MAPPO-style centralized training and decentralized execution.
4. Add hierarchical graph-safe coordination with candidate subgoal selection.
5. Run ablations on communication radius, packet loss, safety constraints, and graph coordination.
6. Add Gazebo/PX4/ROS 2 validation after the lightweight simulator is stable.

## Phase 1 Scope

Phase 1 is simulator-first.
It includes the lightweight environment, metrics, baselines, MAPPO training, graph-safe MARL extensions, and reproducible experiments.

LLM modules, GACG modules, direct Gazebo training, and image-based visual perception are out of scope for Phase 1.

