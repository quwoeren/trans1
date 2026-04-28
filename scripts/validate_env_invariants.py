"""Validate environment invariants over deterministic random rollouts."""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from envs.belief_map import compute_belief_entropy
from envs.candidate_generator import CandidateGenerationConfig
from envs.coverage_search_env import CoverageSearchEnv, CoverageSearchEnvConfig
from envs.map_generator import MapGenerationConfig, PriorityZoneConfig

DEFAULT_MAP_SIZES = ((20, 20), (40, 40))
DEFAULT_NUM_AGENTS = (2, 4, 6)
DEFAULT_NUM_TARGETS = (3, 10)
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_EPISODE_LENGTH = 100

REQUIRED_METRIC_KEYS = (
    "coverage_ratio",
    "weighted_aoi",
    "detected_targets",
    "collision_count",
    "no_fly_violation_count",
    "near_miss_count",
    "safety_interventions",
    "mission_success",
    "connectivity_ratio",
    "isolated_agents",
    "mean_energy",
    "episode_length",
    "cumulative_reward",
)

CHECKED_INVARIANTS = (
    "initial_uavs_not_in_obstacles",
    "initial_uavs_not_in_no_fly_zones",
    "initial_targets_not_in_obstacles",
    "initial_targets_not_in_no_fly_zones",
    "coverage_ratio_in_unit_interval",
    "weighted_aoi_finite_non_negative",
    "belief_values_in_unit_interval",
    "belief_entropy_finite_non_negative",
    "communication_adjacency_diagonal_zero",
    "action_masks_correct_shape",
    "every_agent_has_valid_action",
    "no_nan_or_inf_in_rollout_outputs",
    "info_metrics_required_keys_present",
)


def run_invariant_validation(
    *,
    map_sizes: Sequence[tuple[int, int]] = DEFAULT_MAP_SIZES,
    num_agents_values: Sequence[int] = DEFAULT_NUM_AGENTS,
    num_targets_values: Sequence[int] = DEFAULT_NUM_TARGETS,
    episode_length: int = DEFAULT_EPISODE_LENGTH,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> dict[str, Any]:
    """Run random rollouts and return a structured invariant summary."""
    if episode_length <= 0:
        raise ValueError("episode_length must be positive")

    failures: list[dict[str, Any]] = []
    settings: list[dict[str, Any]] = []
    total_steps = 0

    for (height, width), num_agents, num_targets, seed in product(
        map_sizes, num_agents_values, num_targets_values, seeds
    ):
        setting = {
            "map_size": f"{height}x{width}",
            "num_agents": int(num_agents),
            "num_targets": int(num_targets),
            "seed": int(seed),
        }
        try:
            steps = _run_one_rollout(
                height=int(height),
                width=int(width),
                num_agents=int(num_agents),
                num_targets=int(num_targets),
                episode_length=int(episode_length),
                seed=int(seed),
            )
            setting["status"] = "pass"
            setting["steps"] = int(steps)
            total_steps += int(steps)
        except AssertionError as error:
            setting["status"] = "fail"
            setting["failure"] = str(error)
            failures.append(dict(setting))
        settings.append(setting)

    return {
        "status": "pass" if not failures else "fail",
        "total_rollouts": len(settings),
        "total_steps": int(total_steps),
        "episode_length": int(episode_length),
        "required_metric_keys": list(REQUIRED_METRIC_KEYS),
        "checked_invariants": list(CHECKED_INVARIANTS),
        "failures": failures,
        "settings": settings,
    }


def build_env_config(
    *,
    height: int,
    width: int,
    num_agents: int,
    num_targets: int,
    episode_length: int,
) -> CoverageSearchEnvConfig:
    """Build a deterministic validation environment config."""
    area = height * width
    obstacle_count = max(1, area // 200)
    no_fly_zone_count = max(1, area // 400)
    priority_count = max(1, area // 800)
    return CoverageSearchEnvConfig(
        map_config=MapGenerationConfig(
            height=height,
            width=width,
            obstacle_count=obstacle_count,
            obstacle_size_range=(2, 4),
            no_fly_zone_count=no_fly_zone_count,
            no_fly_zone_size_range=(2, 5),
            priority_zones=(
                PriorityZoneConfig(
                    name="high",
                    weight=2.0,
                    count=priority_count,
                    size_range=(3, 5),
                ),
            ),
            num_uavs=num_agents,
            num_targets=num_targets,
            max_placement_attempts=10_000,
        ),
        candidate_config=CandidateGenerationConfig(
            k_candidates=6,
            sensing_radius=2.0,
            min_uav_distance=1.0,
        ),
        max_steps=episode_length,
        sensing_radius=2.0,
        local_patch_radius=2,
        comm_radius=max(4.0, min(height, width) / 4.0),
        packet_loss_prob=0.1,
        initial_energy=100.0,
        energy_cost_per_step=0.1,
        safety_shield_enabled=True,
    )


def _run_one_rollout(
    *,
    height: int,
    width: int,
    num_agents: int,
    num_targets: int,
    episode_length: int,
    seed: int,
) -> int:
    """Run one seeded random rollout and assert invariants at each state."""
    env = CoverageSearchEnv(
        build_env_config(
            height=height,
            width=width,
            num_agents=num_agents,
            num_targets=num_targets,
            episode_length=episode_length,
        )
    )
    rng = np.random.default_rng(_rollout_rng_seed(height, width, num_agents, num_targets, seed))
    observations, state, info = env.reset(seed=seed)
    context = _context(height, width, num_agents, num_targets, seed, step=0)
    _assert_initial_positions_on_valid_cells(state, context)
    _assert_runtime_invariants(env, observations, state, info, context)

    steps = 0
    terminated = False
    truncated = False
    while steps < episode_length and not (terminated or truncated):
        actions = _select_random_valid_actions(env, observations, rng, context)
        observations, state, reward, terminated, truncated, info = env.step(actions)
        steps += 1
        context = _context(height, width, num_agents, num_targets, seed, step=steps)
        assert np.isfinite(reward), f"{context}: reward is not finite"
        _assert_runtime_invariants(env, observations, state, info, context)

    assert steps > 0, f"{context}: rollout did not execute any steps"
    assert steps <= episode_length, f"{context}: rollout exceeded episode length"
    return steps


def _assert_initial_positions_on_valid_cells(state: dict[str, Any], context: str) -> None:
    obstacle_map = state["obstacle_map"].astype(np.bool_)
    no_fly_map = state["no_fly_map"].astype(np.bool_)
    for name, positions in (
        ("uav_positions", state["uav_positions"]),
        ("target_positions", state["target_positions"]),
    ):
        for raw_position in positions:
            row, col = (int(raw_position[0]), int(raw_position[1]))
            assert not obstacle_map[row, col], (
                f"{context}: {name} initialized in obstacle cell {(row, col)}"
            )
            assert not no_fly_map[row, col], (
                f"{context}: {name} initialized in no-fly cell {(row, col)}"
            )


def _assert_runtime_invariants(
    env: CoverageSearchEnv,
    observations: list[dict[str, Any]],
    state: dict[str, Any],
    info: dict[str, Any],
    context: str,
) -> None:
    metrics = _assert_info_metrics(info, context)
    coverage_ratio = float(metrics["coverage_ratio"])
    weighted_aoi = float(metrics["weighted_aoi"])
    assert 0.0 <= coverage_ratio <= 1.0, (
        f"{context}: coverage_ratio out of range: {coverage_ratio}"
    )
    assert np.isfinite(weighted_aoi) and weighted_aoi >= 0.0, (
        f"{context}: weighted_aoi must be finite and non-negative: {weighted_aoi}"
    )

    belief_map = state["belief_map"].astype(np.float64)
    assert np.all((0.0 <= belief_map) & (belief_map <= 1.0)), (
        f"{context}: belief_map contains values outside [0, 1]"
    )
    obstacle_map = state["obstacle_map"].astype(np.bool_)
    no_fly_map = state["no_fly_map"].astype(np.bool_)
    valid_map = ~(obstacle_map | no_fly_map)
    belief_entropy = compute_belief_entropy(belief_map, valid_map)
    assert np.isfinite(belief_entropy) and belief_entropy >= 0.0, (
        f"{context}: belief entropy must be finite and non-negative: {belief_entropy}"
    )

    adjacency = env.get_comm_graph().adjacency_matrix
    assert adjacency.shape == (env.num_agents, env.num_agents), (
        f"{context}: adjacency shape {adjacency.shape} does not match num_agents"
    )
    assert np.all(np.diag(adjacency) == 0), f"{context}: adjacency diagonal is not zero"

    _assert_non_negative_integer(metrics, "collision_count", context)
    _assert_non_negative_integer(metrics, "no_fly_violation_count", context)
    _assert_action_masks(env, observations, context)
    _assert_all_finite(observations, f"{context}: observations")
    _assert_all_finite(state, f"{context}: state")
    _assert_all_finite(metrics, f"{context}: metrics")


def _assert_info_metrics(info: dict[str, Any], context: str) -> dict[str, Any]:
    assert "metrics" in info, f"{context}: info missing 'metrics'"
    metrics = info["metrics"]
    assert isinstance(metrics, dict), f"{context}: info['metrics'] is not a dict"
    missing = sorted(set(REQUIRED_METRIC_KEYS) - set(metrics))
    assert not missing, f"{context}: info['metrics'] missing keys: {missing}"
    return metrics


def _assert_non_negative_integer(metrics: dict[str, Any], key: str, context: str) -> None:
    value = metrics[key]
    assert isinstance(value, (int, np.integer)) and not isinstance(value, bool), (
        f"{context}: {key} is not an integer: {value!r}"
    )
    assert int(value) >= 0, f"{context}: {key} is negative: {value}"


def _assert_action_masks(
    env: CoverageSearchEnv,
    observations: list[dict[str, Any]],
    context: str,
) -> None:
    assert len(observations) == env.num_agents, (
        f"{context}: observations length does not match num_agents"
    )
    for agent_id, observation in enumerate(observations):
        mask = env.get_avail_actions(agent_id)
        expected_actions = int(observation["candidate_features"].shape[0])
        assert mask.dtype == np.bool_, f"{context}: action mask dtype is not bool"
        assert mask.shape == (expected_actions,), (
            f"{context}: action mask shape {mask.shape} does not match "
            f"candidate count {expected_actions} for agent {agent_id}"
        )
        assert bool(np.any(mask)), f"{context}: action mask has no valid actions"


def _select_random_valid_actions(
    env: CoverageSearchEnv,
    observations: list[dict[str, Any]],
    rng: np.random.Generator,
    context: str,
) -> list[int]:
    _assert_action_masks(env, observations, context)
    actions: list[int] = []
    for agent_id in range(env.num_agents):
        valid_actions = np.flatnonzero(env.get_avail_actions(agent_id))
        actions.append(int(rng.choice(valid_actions)))
    return actions


def _assert_all_finite(value: Any, path: str) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _assert_all_finite(child, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _assert_all_finite(child, f"{path}[{index}]")
        return

    array = np.asarray(value)
    if array.dtype == object:
        for index, child in enumerate(array.ravel()):
            _assert_all_finite(child, f"{path}[{index}]")
        return
    if np.issubdtype(array.dtype, np.number):
        assert np.all(np.isfinite(array)), f"{path}: contains NaN or inf"


def _rollout_rng_seed(
    height: int,
    width: int,
    num_agents: int,
    num_targets: int,
    seed: int,
) -> int:
    return (
        int(seed)
        + 1_000 * int(num_targets)
        + 10_000 * int(num_agents)
        + 100_000 * int(width)
        + 1_000_000 * int(height)
    )


def _context(
    height: int,
    width: int,
    num_agents: int,
    num_targets: int,
    seed: int,
    *,
    step: int,
) -> str:
    return (
        f"map={height}x{width} agents={num_agents} targets={num_targets} "
        f"seed={seed} step={step}"
    )


def _parse_csv_ints(value: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in value.split(",") if part.strip())


def _parse_map_sizes(value: str) -> tuple[tuple[int, int], ...]:
    sizes: list[tuple[int, int]] = []
    for raw_size in value.split(","):
        if not raw_size.strip():
            continue
        height_text, width_text = raw_size.lower().split("x", 1)
        sizes.append((int(height_text), int(width_text)))
    return tuple(sizes)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-sizes", default="20x20,40x40")
    parser.add_argument("--num-agents", default="2,4,6")
    parser.add_argument("--num-targets", default="3,10")
    parser.add_argument("--episode-length", type=int, default=DEFAULT_EPISODE_LENGTH)
    parser.add_argument("--seeds", default="0,1,2,3,4")
    args = parser.parse_args(argv)

    summary = run_invariant_validation(
        map_sizes=_parse_map_sizes(args.map_sizes),
        num_agents_values=_parse_csv_ints(args.num_agents),
        num_targets_values=_parse_csv_ints(args.num_targets),
        episode_length=args.episode_length,
        seeds=_parse_csv_ints(args.seeds),
    )
    print(json.dumps(_compact_summary(summary), indent=2, sort_keys=True))
    if summary["status"] != "pass":
        raise SystemExit(1)


def _compact_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Return a concise JSON payload for CLI output."""
    return {
        "status": summary["status"],
        "total_rollouts": summary["total_rollouts"],
        "total_steps": summary["total_steps"],
        "episode_length": summary["episode_length"],
        "failures": summary["failures"],
    }


if __name__ == "__main__":
    main()
