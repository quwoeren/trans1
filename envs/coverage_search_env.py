"""Lightweight multi-UAV persistent coverage and target search environment."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from envs.belief_map import (
    compute_belief_entropy,
    compute_weighted_aoi,
    detect_targets,
    initialize_belief_map,
    make_circular_observation_mask,
    update_age_map,
    update_belief_map,
    update_coverage_map,
)
from envs.candidate_generator import (
    CandidateGenerationConfig,
    CandidateSubgoal,
    generate_candidate_subgoals,
)
from envs.comm_model import CommunicationGraph, compute_communication_graph
from envs.map_generator import GeneratedGridMap, MapGenerationConfig, generate_grid_map
from envs.safety_model import (
    count_runtime_safety_events,
    is_position_safe,
    project_to_nearest_safe_candidate,
)

GridPosition = tuple[int, int]


@dataclass(frozen=True)
class RewardConfig:
    """Scalar reward weights for the lightweight environment."""

    coverage_gain: float = 1.0
    target_detection: float = 10.0
    belief_entropy_reduction: float = 0.1
    weighted_aoi_reduction: float = 0.05
    repeated_coverage: float = 0.1
    energy: float = 0.02
    safety_violation: float = 2.0
    communication_isolation: float = 0.2


@dataclass(frozen=True)
class CoverageSearchEnvConfig:
    """Configuration for the lightweight coverage-search environment."""

    map_config: MapGenerationConfig
    candidate_config: CandidateGenerationConfig
    max_steps: int = 200
    sensing_radius: float = 2.0
    local_patch_radius: int = 3
    comm_radius: float = 6.0
    packet_loss_prob: float = 0.0
    block_obstacles_for_comm: bool = False
    initial_energy: float = 100.0
    energy_cost_per_step: float = 0.1
    belief_prior: float = 0.5
    miss_decay: float = 0.5
    safety_shield_enabled: bool = True
    reward: RewardConfig = RewardConfig()

    def __post_init__(self) -> None:
        """Validate environment parameters."""
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if self.sensing_radius < 0:
            raise ValueError("sensing_radius must be non-negative")
        if self.local_patch_radius < 0:
            raise ValueError("local_patch_radius must be non-negative")
        if self.comm_radius < 0:
            raise ValueError("comm_radius must be non-negative")
        if not 0.0 <= self.packet_loss_prob <= 1.0:
            raise ValueError("packet_loss_prob must be in [0, 1]")
        if self.initial_energy < 0:
            raise ValueError("initial_energy must be non-negative")
        if self.energy_cost_per_step < 0:
            raise ValueError("energy_cost_per_step must be non-negative")
        if not 0.0 <= self.belief_prior <= 1.0:
            raise ValueError("belief_prior must be in [0, 1]")
        if not 0.0 <= self.miss_decay <= 1.0:
            raise ValueError("miss_decay must be in [0, 1]")


class CoverageSearchEnv:
    """Fast 2D multi-UAV environment for coverage and target search.

    Agents select high-level candidate subgoal indices. The environment moves
    each UAV by one safe grid step toward the selected subgoal and updates
    coverage, age, belief, communication, safety, and metrics.
    """

    def __init__(self, config: CoverageSearchEnvConfig) -> None:
        self.config = config
        self.num_agents = config.map_config.num_uavs
        self._rng = np.random.default_rng()
        self._base_seed = 0
        self._is_reset = False

    def reset(
        self, seed: int | None = None
    ) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        """Reset the environment and return observations, state, and info."""
        self._base_seed = 0 if seed is None else int(seed)
        self._rng = np.random.default_rng(seed)
        self._map = generate_grid_map(self.config.map_config, seed=seed)
        self.valid_map = ~(self._map.obstacle_map | self._map.no_fly_map)
        self.uav_positions = list(self._map.uav_start_positions)
        self.base_positions = list(self._map.uav_start_positions)
        self.current_subgoals = list(self.uav_positions)
        self.target_positions = list(self._map.target_positions)
        self.detected_targets: set[GridPosition] = set()
        self.energy = np.full(self.num_agents, self.config.initial_energy, dtype=np.float64)
        self.coverage_map = np.zeros(self._map.obstacle_map.shape, dtype=np.float64)
        self.age_map = np.zeros(self._map.obstacle_map.shape, dtype=np.int64)
        self.belief_map = initialize_belief_map(
            self._map.obstacle_map.shape,
            prior=self.config.belief_prior,
            valid_mask=self.valid_map,
        )
        self.confirmed_target_map = np.zeros(self._map.obstacle_map.shape, dtype=np.bool_)
        self.step_count = 0
        self.collision_count = 0
        self.no_fly_violation_count = 0
        self.near_miss_count = 0
        self.safety_interventions = 0
        self.cumulative_reward = 0.0

        self._apply_initial_observation()
        self.comm_graph = self._compute_comm_graph()
        self._candidate_sets = self._generate_all_candidates()
        self.metrics = self._compute_metrics()
        self._is_reset = True

        info = {
            "step_count": self.step_count,
            "metrics": self.get_metrics(),
            "seed": seed,
        }
        return self._build_all_obs(), self.get_state(), info

    def step(
        self, actions: list[int] | tuple[int, ...] | NDArray[np.integer],
    ) -> tuple[list[dict[str, Any]], dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Apply one high-level action per agent and advance the simulation."""
        self._require_reset()
        if len(actions) != self.num_agents:
            raise ValueError("actions length must match num_agents")

        previous_coverage = self.coverage_map.copy()
        previous_entropy = compute_belief_entropy(self.belief_map, self.valid_map)
        previous_aoi = compute_weighted_aoi(
            self.age_map, self._map.priority_map, self.valid_map
        )

        selected_subgoals, selection_interventions = self._select_subgoals(actions)
        new_positions, movement_interventions, energy_used = self._move_uavs(selected_subgoals)
        self.uav_positions = new_positions
        self.current_subgoals = selected_subgoals
        self.energy = np.maximum(0.0, self.energy - energy_used)

        safety_events = count_runtime_safety_events(
            positions=self.uav_positions,
            obstacle_map=self._map.obstacle_map,
            no_fly_map=self._map.no_fly_map,
            min_uav_distance=self.config.candidate_config.min_uav_distance,
        )
        step_collisions = safety_events["collision"]
        step_no_fly_violations = safety_events["no_fly_zone"]
        step_near_misses = safety_events["near_miss"]
        self.collision_count += step_collisions
        self.no_fly_violation_count += step_no_fly_violations
        self.near_miss_count += step_near_misses
        step_interventions = selection_interventions + movement_interventions
        self.safety_interventions += step_interventions

        observed_mask = self._combined_observation_mask()
        detected = detect_targets(
            uav_positions=self.uav_positions,
            target_positions=self.target_positions,
            sensing_radius=self.config.sensing_radius,
            map_shape=self._map.obstacle_map.shape,
            valid_mask=self.valid_map,
        )
        new_detected = set(detected) - self.detected_targets
        self.detected_targets.update(detected)

        self.coverage_map = update_coverage_map(
            self.coverage_map, observed_mask, self.valid_map
        )
        self.age_map = update_age_map(self.age_map, observed_mask, self.valid_map)
        belief_update = update_belief_map(
            self.belief_map,
            observed_mask,
            list(detected),
            valid_mask=self.valid_map,
            confirmed_target_map=self.confirmed_target_map,
            miss_decay=self.config.miss_decay,
        )
        self.belief_map = belief_update.belief_map
        self.confirmed_target_map = belief_update.confirmed_target_map

        self.step_count += 1
        self.comm_graph = self._compute_comm_graph()
        self._candidate_sets = self._generate_all_candidates()
        self.metrics = self._compute_metrics()

        reward_components = self._compute_reward_components(
            previous_coverage=previous_coverage,
            previous_entropy=previous_entropy,
            previous_aoi=previous_aoi,
            observed_mask=observed_mask,
            new_detected_count=len(new_detected),
            energy_used=float(np.sum(energy_used)),
            step_interventions=step_interventions,
            step_collisions=step_collisions,
            step_no_fly_violations=step_no_fly_violations,
            step_near_misses=step_near_misses,
        )
        reward = float(sum(reward_components.values()))
        self.cumulative_reward += reward

        terminated = len(self.detected_targets) == len(self.target_positions)
        truncated = self.step_count >= self.config.max_steps
        info = {
            "reward_components": reward_components,
            "metrics": self.get_metrics(),
            "safety_interventions": step_interventions,
            "collision_count": step_collisions,
            "no_fly_violation_count": step_no_fly_violations,
            "near_miss_count": step_near_misses,
            "selected_subgoals": list(selected_subgoals),
            "detected_targets": sorted(new_detected),
        }
        return self._build_all_obs(), self.get_state(), reward, terminated, truncated, info

    def get_obs(self, agent_id: int) -> dict[str, Any]:
        """Return one agent's decentralized observation."""
        self._require_reset()
        self._validate_agent_id(agent_id)
        return self._build_obs(agent_id)

    def get_state(self) -> dict[str, Any]:
        """Return centralized simulator state for CTDE training and evaluation."""
        self._require_reset()
        return {
            "step_count": self.step_count,
            "uav_positions": np.asarray(self.uav_positions, dtype=np.int64),
            "target_positions": np.asarray(self.target_positions, dtype=np.int64),
            "detected_target_map": self.confirmed_target_map.copy(),
            "obstacle_map": self._map.obstacle_map.copy(),
            "no_fly_map": self._map.no_fly_map.copy(),
            "coverage_map": self.coverage_map.copy(),
            "age_map": self.age_map.copy(),
            "belief_map": self.belief_map.copy(),
            "priority_map": self._map.priority_map.copy(),
            "energy": self.energy.copy(),
            "comm_adjacency": self.comm_graph.adjacency_matrix.copy(),
            "comm_link_quality": self.comm_graph.link_quality_matrix.copy(),
        }

    def get_avail_actions(self, agent_id: int) -> NDArray[np.bool_]:
        """Return a boolean mask for the current candidate actions."""
        self._require_reset()
        self._validate_agent_id(agent_id)
        if not self.config.safety_shield_enabled:
            return np.ones(len(self._candidate_sets[agent_id]), dtype=np.bool_)
        return np.array(
            [candidate.is_safe for candidate in self._candidate_sets[agent_id]],
            dtype=np.bool_,
        )

    def get_comm_graph(self) -> CommunicationGraph:
        """Return the current communication graph."""
        self._require_reset()
        return self.comm_graph

    def get_metrics(self) -> dict[str, float | int]:
        """Return current scalar metrics."""
        self._require_reset()
        return dict(self.metrics)

    def _apply_initial_observation(self) -> None:
        """Apply sensing at reset without aging valid cells."""
        observed_mask = self._combined_observation_mask()
        detected = detect_targets(
            uav_positions=self.uav_positions,
            target_positions=self.target_positions,
            sensing_radius=self.config.sensing_radius,
            map_shape=self._map.obstacle_map.shape,
            valid_mask=self.valid_map,
        )
        self.detected_targets.update(detected)
        self.coverage_map = update_coverage_map(
            self.coverage_map, observed_mask, self.valid_map
        )
        belief_update = update_belief_map(
            self.belief_map,
            observed_mask,
            detected,
            valid_mask=self.valid_map,
            confirmed_target_map=self.confirmed_target_map,
            miss_decay=self.config.miss_decay,
        )
        self.belief_map = belief_update.belief_map
        self.confirmed_target_map = belief_update.confirmed_target_map

    def _select_subgoals(
        self, actions: list[int] | tuple[int, ...] | NDArray[np.integer]
    ) -> tuple[list[GridPosition], int]:
        """Select subgoals, optionally replacing unsafe choices through the shield."""
        selected: list[GridPosition] = []
        interventions = 0
        for agent_id, raw_action in enumerate(actions):
            action = int(raw_action)
            candidates = self._candidate_sets[agent_id]
            other_positions = self._other_positions(agent_id, self.uav_positions)
            valid_action = 0 <= action < len(candidates)
            if valid_action:
                target = candidates[action].position
                candidate_marked_safe = candidates[action].is_safe
            else:
                target = self.uav_positions[agent_id]
                candidate_marked_safe = False

            if not self.config.safety_shield_enabled:
                selected.append(target)
                continue

            dynamic_config = self._candidate_config_for_agent(agent_id)
            target_is_safe = candidate_marked_safe and is_position_safe(
                target,
                self._map.obstacle_map,
                self._map.no_fly_map,
                other_uav_positions=other_positions,
                min_uav_distance=dynamic_config.min_uav_distance,
                current_position=self.uav_positions[agent_id],
                base_position=self.base_positions[agent_id],
                remaining_energy=float(self.energy[agent_id]),
                energy_cost_per_cell=dynamic_config.energy_cost_per_cell,
                enforce_return_feasibility=dynamic_config.enforce_return_feasibility,
            )
            if not valid_action or not target_is_safe:
                fallback = project_to_nearest_safe_candidate(
                    selected_position=target,
                    candidate_positions=[candidate.position for candidate in candidates],
                    obstacle_map=self._map.obstacle_map,
                    no_fly_map=self._map.no_fly_map,
                    other_uav_positions=other_positions,
                    min_uav_distance=dynamic_config.min_uav_distance,
                    current_position=self.uav_positions[agent_id],
                    base_position=self.base_positions[agent_id],
                    remaining_energy=float(self.energy[agent_id]),
                    energy_cost_per_cell=dynamic_config.energy_cost_per_cell,
                    enforce_return_feasibility=dynamic_config.enforce_return_feasibility,
                )
                target = fallback if fallback is not None else self.uav_positions[agent_id]
                interventions += 1
            selected.append(target)
        return selected, interventions

    def _move_uavs(
        self, selected_subgoals: list[GridPosition]
    ) -> tuple[list[GridPosition], int, NDArray[np.float64]]:
        """Move each UAV one grid step toward its selected subgoal."""
        next_positions: list[GridPosition] = []
        interventions = 0
        energy_used = np.zeros(self.num_agents, dtype=np.float64)
        for agent_id, target in enumerate(selected_subgoals):
            current = self.uav_positions[agent_id]
            other_positions = next_positions + self.uav_positions[agent_id + 1 :]
            if self.config.safety_shield_enabled:
                step = self._safe_shortest_step(
                    current=current,
                    target=target,
                    other_positions=other_positions,
                    agent_id=agent_id,
                )
                if step != target and current != target and step == current:
                    interventions += 1
            else:
                step = self._unshielded_shortest_step(current=current, target=target)
            next_positions.append(step)
            energy_used[agent_id] = (
                self._grid_distance(current, step) * self.config.energy_cost_per_step
            )
        return next_positions, interventions, energy_used

    def _safe_shortest_step(
        self,
        *,
        current: GridPosition,
        target: GridPosition,
        other_positions: list[GridPosition],
        agent_id: int,
    ) -> GridPosition:
        """Return the safest 4-connected step that minimizes distance to target."""
        candidates = [
            current,
            (current[0] - 1, current[1]),
            (current[0] + 1, current[1]),
            (current[0], current[1] - 1),
            (current[0], current[1] + 1),
        ]
        candidates = sorted(
            candidates,
            key=lambda position: (
                self._grid_distance(position, target),
                self._grid_distance(position, current),
                position[0],
                position[1],
            ),
        )
        dynamic_config = self._candidate_config_for_agent(agent_id)
        for candidate in candidates:
            if is_position_safe(
                candidate,
                self._map.obstacle_map,
                self._map.no_fly_map,
                other_uav_positions=other_positions,
                min_uav_distance=dynamic_config.min_uav_distance,
                current_position=current,
                base_position=self.base_positions[agent_id],
                remaining_energy=float(self.energy[agent_id]),
                energy_cost_per_cell=dynamic_config.energy_cost_per_cell,
                enforce_return_feasibility=dynamic_config.enforce_return_feasibility,
            ):
                return candidate
        return current

    def _unshielded_shortest_step(
        self,
        *,
        current: GridPosition,
        target: GridPosition,
    ) -> GridPosition:
        """Return the closest in-bounds, non-obstacle step without no-fly/proximity checks."""
        candidates = [
            current,
            (current[0] - 1, current[1]),
            (current[0] + 1, current[1]),
            (current[0], current[1] - 1),
            (current[0], current[1] + 1),
        ]
        candidates = sorted(
            candidates,
            key=lambda position: (
                self._grid_distance(position, target),
                self._grid_distance(position, current),
                position[0],
                position[1],
            ),
        )
        for candidate in candidates:
            if self._in_bounds(candidate) and not self._map.obstacle_map[candidate]:
                return candidate
        return current

    def _generate_all_candidates(self) -> list[list[CandidateSubgoal]]:
        """Generate candidate subgoals for every agent."""
        candidate_sets: list[list[CandidateSubgoal]] = []
        for agent_id, position in enumerate(self.uav_positions):
            candidate_sets.append(
                generate_candidate_subgoals(
                    uav_position=position,
                    base_position=self.base_positions[agent_id],
                    coverage_map=self.coverage_map,
                    age_map=self.age_map,
                    belief_map=self.belief_map,
                    priority_map=self._map.priority_map,
                    obstacle_map=self._map.obstacle_map,
                    no_fly_map=self._map.no_fly_map,
                    config=self._candidate_config_for_agent(agent_id),
                    other_uav_positions=self._other_positions(agent_id, self.uav_positions),
                    seed=self._candidate_seed(agent_id),
                )
            )
        return candidate_sets

    def _candidate_config_for_agent(self, agent_id: int) -> CandidateGenerationConfig:
        """Return candidate config with the agent's current energy."""
        return replace(
            self.config.candidate_config,
            remaining_energy=float(self.energy[agent_id]),
        )

    def _candidate_seed(self, agent_id: int) -> int:
        """Return deterministic candidate seed for the current step and agent."""
        return self._base_seed + self.step_count * 10_000 + agent_id

    def _combined_observation_mask(self) -> NDArray[np.bool_]:
        """Return union of all UAV circular sensing footprints."""
        observed = np.zeros(self._map.obstacle_map.shape, dtype=np.bool_)
        for position in self.uav_positions:
            observed |= make_circular_observation_mask(
                shape=self._map.obstacle_map.shape,
                center=position,
                radius=self.config.sensing_radius,
                valid_mask=self.valid_map,
            )
        return observed

    def _compute_comm_graph(self) -> CommunicationGraph:
        """Compute communication graph from current UAV positions."""
        return compute_communication_graph(
            uav_positions=self.uav_positions,
            comm_radius=self.config.comm_radius,
            obstacle_map=self._map.obstacle_map,
            block_obstacles=self.config.block_obstacles_for_comm,
            packet_loss_prob=self.config.packet_loss_prob,
            seed=self._base_seed + self.step_count,
        )

    def _compute_reward_components(
        self,
        *,
        previous_coverage: NDArray[np.float64],
        previous_entropy: float,
        previous_aoi: float,
        observed_mask: NDArray[np.bool_],
        new_detected_count: int,
        energy_used: float,
        step_interventions: int,
        step_collisions: int,
        step_no_fly_violations: int,
        step_near_misses: int,
    ) -> dict[str, float]:
        """Compute signed scalar reward components for the latest step."""
        coverage_gain = float(np.sum((previous_coverage < 1.0) & (self.coverage_map >= 1.0)))
        repeated_coverage = float(np.sum((previous_coverage >= 1.0) & observed_mask & self.valid_map))
        entropy_reduction = previous_entropy - compute_belief_entropy(
            self.belief_map, self.valid_map
        )
        new_aoi = compute_weighted_aoi(self.age_map, self._map.priority_map, self.valid_map)
        aoi_reduction = previous_aoi - new_aoi
        isolated = self.comm_graph.num_isolated_uavs
        reward_config = self.config.reward
        return {
            "coverage_reward": reward_config.coverage_gain * coverage_gain,
            "target_detection_reward": reward_config.target_detection * new_detected_count,
            "belief_entropy_reward": reward_config.belief_entropy_reduction
            * entropy_reduction,
            "weighted_aoi_reward": reward_config.weighted_aoi_reduction * aoi_reduction,
            "repeated_coverage_penalty": -reward_config.repeated_coverage
            * repeated_coverage,
            "energy_penalty": -reward_config.energy * energy_used,
            "safety_violation_penalty": -reward_config.safety_violation
            * (
                step_interventions
                + step_collisions
                + step_no_fly_violations
                + step_near_misses
            ),
            "communication_isolation_penalty": -reward_config.communication_isolation
            * isolated,
        }

    def _compute_metrics(self) -> dict[str, float | int]:
        """Compute current environment metrics."""
        valid_count = int(np.sum(self.valid_map))
        covered_count = float(np.sum((self.coverage_map >= 1.0) & self.valid_map))
        coverage_ratio = 0.0 if valid_count == 0 else covered_count / valid_count
        weighted_aoi = compute_weighted_aoi(
            self.age_map, self._map.priority_map, self.valid_map
        )
        return {
            "coverage_ratio": float(coverage_ratio),
            "weighted_aoi": float(weighted_aoi),
            "detected_targets": int(len(self.detected_targets)),
            "collision_count": int(self.collision_count),
            "no_fly_violation_count": int(self.no_fly_violation_count),
            "near_miss_count": int(self.near_miss_count),
            "safety_interventions": int(self.safety_interventions),
            "mission_success": int(len(self.detected_targets) == len(self.target_positions)),
            "connectivity_ratio": float(self.comm_graph.connectivity_ratio),
            "isolated_agents": int(self.comm_graph.num_isolated_uavs),
            "mean_energy": float(np.mean(self.energy)) if self.energy.size else 0.0,
            "episode_length": int(self.step_count),
            "cumulative_reward": float(self.cumulative_reward),
        }

    def _build_all_obs(self) -> list[dict[str, Any]]:
        """Build observations for every agent."""
        return [self._build_obs(agent_id) for agent_id in range(self.num_agents)]

    def _build_obs(self, agent_id: int) -> dict[str, Any]:
        """Build one decentralized observation dictionary."""
        candidates = self._candidate_sets[agent_id]
        return {
            "local_patch": self._local_patch(self.uav_positions[agent_id]),
            "self_state": self._self_state(agent_id),
            "candidate_features": self._candidate_features(candidates),
            "neighbor_summary": self._neighbor_summary(agent_id),
        }

    def _local_patch(self, center: GridPosition) -> NDArray[np.float64]:
        """Return local map patch with six channels around a UAV."""
        radius = self.config.local_patch_radius
        size = 2 * radius + 1
        patch = np.zeros((6, size, size), dtype=np.float64)
        max_age = max(1.0, float(np.max(self.age_map[self.valid_map])) if np.any(self.valid_map) else 1.0)
        layers = (
            self._map.obstacle_map.astype(np.float64),
            self._map.no_fly_map.astype(np.float64),
            self.coverage_map.astype(np.float64),
            self.age_map.astype(np.float64) / max_age,
            self.belief_map.astype(np.float64),
            self._map.priority_map.astype(np.float64),
        )
        for patch_row, row in enumerate(range(center[0] - radius, center[0] + radius + 1)):
            for patch_col, col in enumerate(
                range(center[1] - radius, center[1] + radius + 1)
            ):
                if not self._in_bounds((row, col)):
                    patch[0, patch_row, patch_col] = 1.0
                    patch[1, patch_row, patch_col] = 1.0
                    continue
                for channel, layer in enumerate(layers):
                    patch[channel, patch_row, patch_col] = layer[row, col]
        return patch

    def _self_state(self, agent_id: int) -> NDArray[np.float64]:
        """Return normalized self state vector."""
        height, width = self._map.obstacle_map.shape
        row, col = self.uav_positions[agent_id]
        subgoal_row, subgoal_col = self.current_subgoals[agent_id]
        return np.array(
            [
                _safe_normalize(row, height - 1),
                _safe_normalize(col, width - 1),
                _safe_normalize(self.energy[agent_id], self.config.initial_energy),
                _safe_normalize(subgoal_row, height - 1),
                _safe_normalize(subgoal_col, width - 1),
            ],
            dtype=np.float64,
        )

    def _candidate_features(
        self, candidates: list[CandidateSubgoal]
    ) -> NDArray[np.float64]:
        """Convert candidate dataclasses into a numeric feature matrix."""
        height, width = self._map.obstacle_map.shape
        rows: list[list[float]] = []
        for candidate in candidates:
            action_type_code = {
                "candidate": 0.0,
                "hover": 1.0,
                "return_to_base": 2.0,
            }.get(candidate.action_type, 0.0)
            rows.append(
                [
                    _safe_normalize(candidate.position[0], height - 1),
                    _safe_normalize(candidate.position[1], width - 1),
                    candidate.expected_coverage_gain,
                    candidate.expected_age_reduction,
                    candidate.target_belief_score,
                    candidate.priority_score,
                    candidate.distance_cost,
                    1.0 if candidate.is_safe else 0.0,
                    candidate.heuristic_score,
                    action_type_code,
                ]
            )
        return np.asarray(rows, dtype=np.float64)

    def _neighbor_summary(self, agent_id: int) -> NDArray[np.float64]:
        """Return simple communication-neighbor summary for one agent."""
        adjacency_row = self.comm_graph.adjacency_matrix[agent_id]
        degree = int(np.sum(adjacency_row))
        possible = max(1, self.num_agents - 1)
        qualities = self.comm_graph.link_quality_matrix[agent_id]
        mean_quality = float(np.sum(qualities) / max(1, degree))
        isolated = 1.0 if degree == 0 else 0.0
        return np.array([degree / possible, mean_quality, isolated], dtype=np.float64)

    def _other_positions(
        self,
        agent_id: int,
        positions: list[GridPosition],
    ) -> list[GridPosition]:
        """Return all UAV positions except one agent."""
        return [position for index, position in enumerate(positions) if index != agent_id]

    def _count_pairwise_collisions(self, positions: list[GridPosition]) -> int:
        """Count UAV pairs closer than the configured minimum distance."""
        min_distance = self.config.candidate_config.min_uav_distance
        if min_distance <= 0:
            return 0
        collisions = 0
        for first in range(len(positions)):
            for second in range(first + 1, len(positions)):
                if self._grid_distance(positions[first], positions[second]) < min_distance:
                    collisions += 1
        return collisions

    def _grid_distance(self, first: GridPosition, second: GridPosition) -> float:
        """Return Euclidean distance between two grid positions."""
        first_array = np.asarray(first, dtype=np.float64)
        second_array = np.asarray(second, dtype=np.float64)
        return float(np.linalg.norm(first_array - second_array))

    def _in_bounds(self, position: GridPosition) -> bool:
        """Return whether a position is inside the map."""
        row, col = position
        height, width = self._map.obstacle_map.shape
        return 0 <= row < height and 0 <= col < width

    def _validate_agent_id(self, agent_id: int) -> None:
        """Validate an agent index."""
        if not 0 <= agent_id < self.num_agents:
            raise IndexError("agent_id out of range")

    def _require_reset(self) -> None:
        """Raise if the environment has not been reset."""
        if not self._is_reset:
            raise RuntimeError("environment must be reset before use")


def _safe_normalize(value: float, denominator: float) -> float:
    """Normalize a scalar while handling zero denominators."""
    if denominator <= 0:
        return 0.0
    return float(value / denominator)
