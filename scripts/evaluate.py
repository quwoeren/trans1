"""Unified evaluation for learning and non-learning UAV policies."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from algorithms.hgs_marl.hierarchical_policy import (
    HGSHierarchicalPolicy,
    obs_batch_to_graph_tensors,
)
from algorithms.mappo.actor import MAPPOActor, obs_batch_to_tensors
from baselines.frontier_search import FrontierSearchPolicy
from baselines.greedy_coverage import GreedyCoveragePolicy
from baselines.lawn_mower import LawnMowerPolicy
from baselines.random_policy import RandomPolicy
from envs.belief_map import compute_belief_entropy
from envs.candidate_generator import CandidateGenerationConfig
from envs.coverage_search_env import CoverageSearchEnv, CoverageSearchEnvConfig
from envs.map_generator import MapGenerationConfig, PriorityZoneConfig

SUPPORTED_METHODS = (
    "random",
    "greedy_coverage",
    "frontier_search",
    "lawn_mower",
    "mappo",
    "hgs_marl",
)

EVAL_METRIC_COLUMNS = (
    "episode_return",
    "coverage_ratio",
    "weighted_coverage_ratio",
    "repeated_coverage_ratio",
    "target_detection_rate",
    "time_to_first_detection",
    "detected_targets",
    "belief_entropy",
    "weighted_aoi",
    "mean_cell_age",
    "max_cell_age",
    "connectivity_ratio",
    "isolated_agents",
    "collision_count",
    "no_fly_violation_count",
    "near_miss_count",
    "safety_interventions",
    "energy_consumption",
    "mission_success",
)

EPISODE_ID_COLUMNS = (
    "method",
    "seed",
    "episode",
    "map_type",
    "num_agents",
    "packet_loss",
    "comm_radius",
    "safety_shield_enabled",
)

Policy = RandomPolicy | GreedyCoveragePolicy | FrontierSearchPolicy | LawnMowerPolicy | MAPPOActor | HGSHierarchicalPolicy

POLICY_VARIANTS = {
    "mappo": ("mappo", False),
    "mappo_safety": ("mappo", True),
    "mappo+safety": ("mappo", True),
    "hgs_marl": ("hgs_marl", True),
    "hgs_marl_no_safety": ("hgs_marl", False),
}


def run_evaluation(
    *,
    method: str,
    config_path: str | Path | None,
    checkpoint_path: str | Path | None,
    num_seeds: int,
    num_episodes: int,
    output_dir: str | Path,
    packet_loss: float | None,
    comm_radius: float | None,
    num_agents: int | None,
    map_type: str,
    safety_shield_enabled: bool,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Evaluate one method over multiple seeds and save CSV and JSON metrics."""
    _validate_method(method)
    if num_seeds <= 0:
        raise ValueError("num_seeds must be positive")
    if num_episodes <= 0:
        raise ValueError("num_episodes must be positive")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    episode_csv = output_path / f"{method}_episodes.csv"
    summary_json = output_path / f"{method}_summary.json"
    checkpoint = None if checkpoint_path in (None, "") else Path(checkpoint_path)
    env_config = build_eval_env_config(
        config_path=config_path,
        packet_loss=packet_loss,
        comm_radius=comm_radius,
        num_agents=num_agents,
        map_type=map_type,
        safety_shield_enabled=safety_shield_enabled,
    )

    rows: list[dict[str, Any]] = []
    for seed in range(num_seeds):
        for episode in range(num_episodes):
            env = CoverageSearchEnv(env_config)
            episode_seed = seed * 10_000 + episode
            obs, _, _ = env.reset(seed=episode_seed)
            policy = make_policy(
                method,
                obs[0],
                seed=episode_seed,
                checkpoint=checkpoint,
                device=device,
            )
            rows.append(
                _run_episode(
                    env=env,
                    policy=policy,
                    method=method,
                    seed=seed,
                    episode=episode,
                    episode_seed=episode_seed,
                    initial_obs=obs,
                    map_type=map_type,
                    device=device,
                )
            )

    _write_csv(episode_csv, rows)
    summary = _build_summary(
        rows=rows,
        method=method,
        config_path=config_path,
        checkpoint_path=checkpoint,
        num_seeds=num_seeds,
        num_episodes=num_episodes,
        env_config=env_config,
        map_type=map_type,
    )
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True))
    return {
        "rows": rows,
        "summary": summary,
        "episode_csv": episode_csv,
        "summary_json": summary_json,
    }


def build_eval_env_config(
    *,
    config_path: str | Path | None,
    packet_loss: float | None,
    comm_radius: float | None,
    num_agents: int | None,
    map_type: str,
    safety_shield_enabled: bool,
) -> CoverageSearchEnvConfig:
    """Build evaluation environment config from file, map type, and overrides."""
    values = _default_config_values(map_type)
    if config_path not in (None, ""):
        values.update(_read_env_config_values(Path(config_path)))

    if num_agents is not None:
        values["num_uavs"] = int(num_agents)
    if packet_loss is not None:
        values["packet_loss_prob"] = float(packet_loss)
    if comm_radius is not None:
        values["comm_radius"] = float(comm_radius)
    values["safety_shield_enabled"] = bool(safety_shield_enabled)

    map_config = MapGenerationConfig(
        height=int(values["height"]),
        width=int(values["width"]),
        obstacle_count=int(values["obstacle_count"]),
        obstacle_size_range=tuple(values["obstacle_size_range"]),
        no_fly_zone_count=int(values["no_fly_zone_count"]),
        no_fly_zone_size_range=tuple(values["no_fly_zone_size_range"]),
        priority_zones=tuple(values["priority_zones"]),
        normal_priority=float(values["normal_priority"]),
        num_uavs=int(values["num_uavs"]),
        num_targets=int(values["num_targets"]),
        max_placement_attempts=int(values["max_placement_attempts"]),
    )
    candidate_config = CandidateGenerationConfig(
        k_candidates=int(values["k_candidates"]),
        sensing_radius=float(values["sensing_radius"]),
        min_uav_distance=float(values["min_uav_distance"]),
    )
    return CoverageSearchEnvConfig(
        map_config=map_config,
        candidate_config=candidate_config,
        max_steps=int(values["max_steps"]),
        sensing_radius=float(values["sensing_radius"]),
        local_patch_radius=int(values["local_patch_radius"]),
        comm_radius=float(values["comm_radius"]),
        packet_loss_prob=float(values["packet_loss_prob"]),
        initial_energy=float(values["initial_energy"]),
        energy_cost_per_step=float(values["energy_cost_per_step"]),
        safety_shield_enabled=bool(values["safety_shield_enabled"]),
    )


def make_policy(
    name: str,
    observation: dict[str, Any],
    *,
    seed: int | None = None,
    checkpoint: str | Path | None = None,
    hidden_dim: int = 64,
    graph_layers: int = 1,
    device: torch.device | str = "cpu",
) -> Policy:
    """Construct a policy by method or legacy variant name."""
    method = _base_method(name)
    if method == "random":
        return RandomPolicy(seed=seed)
    if method == "greedy_coverage":
        return GreedyCoveragePolicy()
    if method == "frontier_search":
        return FrontierSearchPolicy()
    if method == "lawn_mower":
        return LawnMowerPolicy()
    if method == "mappo":
        policy: Policy = MAPPOActor.from_observation(
            observation, hidden_dim=hidden_dim
        ).to(device)
    elif method == "hgs_marl":
        policy = HGSHierarchicalPolicy.from_observation(
            observation,
            hidden_dim=hidden_dim,
            graph_layers=graph_layers,
        ).to(device)
    else:
        raise ValueError(f"unsupported method: {name}")

    if checkpoint not in (None, ""):
        _load_policy_checkpoint(policy, Path(checkpoint), method=method, device=device)
    if isinstance(policy, torch.nn.Module):
        policy.eval()
    return policy


def evaluate_policy(
    policy: Policy,
    env: CoverageSearchEnv,
    *,
    episodes: int = 1,
    seed: int = 0,
    metrics_path: str | Path | None = None,
    device: torch.device | str = "cpu",
) -> list[dict[str, float | int]]:
    """Compatibility helper for evaluating an already constructed policy."""
    rows: list[dict[str, float | int]] = []
    for episode in range(episodes):
        obs, _, _ = env.reset(seed=seed + episode)
        row = _run_episode(
            env=env,
            policy=policy,
            method=getattr(policy, "name", policy.__class__.__name__),
            seed=seed,
            episode=episode,
            episode_seed=seed + episode,
            initial_obs=obs,
            map_type="custom",
            device=device,
        )
        rows.append({key: row[key] for key in EVAL_METRIC_COLUMNS})
    if metrics_path is not None:
        _write_csv(Path(metrics_path), rows)
    return rows


def evaluate_variants(
    *,
    variants: tuple[str, ...] | list[str],
    episodes: int = 1,
    seed: int = 0,
    metrics_path: str | Path | None = None,
    hidden_dim: int = 64,
    graph_layers: int = 1,
    device: torch.device | str = "cpu",
) -> list[dict[str, float | int | str]]:
    """Evaluate legacy MAPPO/HGS safety variants."""
    rows: list[dict[str, float | int | str]] = []
    for variant in variants:
        method, shield_enabled = _parse_policy_variant(variant)
        env_config = build_eval_env_config(
            config_path=None,
            packet_loss=0.0,
            comm_radius=6.0,
            num_agents=3,
            map_type="urban",
            safety_shield_enabled=shield_enabled,
        )
        env = CoverageSearchEnv(env_config)
        obs, _, _ = env.reset(seed=seed)
        policy = make_policy(
            method,
            obs[0],
            seed=seed,
            hidden_dim=hidden_dim,
            graph_layers=graph_layers,
            device=device,
        )
        for episode_row in evaluate_policy(
            policy,
            env,
            episodes=episodes,
            seed=seed,
            metrics_path=None,
            device=device,
        ):
            rows.append(
                {
                    "variant": variant,
                    "safety_shield_enabled": int(shield_enabled),
                    **episode_row,
                }
            )

    if metrics_path is not None:
        _write_csv(Path(metrics_path), rows)
    return rows


def _run_episode(
    *,
    env: CoverageSearchEnv,
    policy: Policy,
    method: str,
    seed: int,
    episode: int,
    episode_seed: int,
    initial_obs: list[dict[str, Any]],
    map_type: str,
    device: torch.device | str,
) -> dict[str, Any]:
    """Run one episode and return a complete metrics row."""
    observations = initial_obs
    terminated = False
    truncated = False
    episode_return = 0.0
    repeated_coverage_count = 0.0
    steps = 0
    state = env.get_state()
    initial_energy = float(np.sum(state["energy"]))
    first_detection: int | None = (
        0 if int(env.get_metrics()["detected_targets"]) > 0 else None
    )

    while not terminated and not truncated:
        actions = _select_actions(policy, env, observations, device=device)
        observations, state, reward, terminated, truncated, info = env.step(actions)
        episode_return += float(reward)
        steps += 1
        if first_detection is None and int(env.get_metrics()["detected_targets"]) > 0:
            first_detection = steps
        repeated_coverage_count += _repeated_coverage_from_info(env, info)

    final_state = env.get_state()
    metric_values = _episode_metrics(
        env=env,
        final_state=final_state,
        episode_return=episode_return,
        repeated_coverage_count=repeated_coverage_count,
        time_to_first_detection=first_detection,
        steps=steps,
        initial_energy=initial_energy,
    )
    return {
        "method": method,
        "seed": int(seed),
        "episode": int(episode),
        "episode_seed": int(episode_seed),
        "map_type": map_type,
        "num_agents": int(env.num_agents),
        "packet_loss": float(env.config.packet_loss_prob),
        "comm_radius": float(env.config.comm_radius),
        "safety_shield_enabled": int(env.config.safety_shield_enabled),
        **metric_values,
    }


def _select_actions(
    policy: Policy,
    env: CoverageSearchEnv,
    observations: list[dict[str, Any]],
    *,
    device: torch.device | str,
) -> list[int]:
    """Select one action per agent for any supported policy type."""
    available_actions = [
        env.get_avail_actions(agent_id) for agent_id in range(env.num_agents)
    ]
    if hasattr(policy, "act_batch") and not isinstance(policy, torch.nn.Module):
        return policy.act_batch(observations, available_actions)
    return _greedy_neural_actions(policy, env, observations, available_actions, device=device)


def _greedy_neural_actions(
    policy: Policy,
    env: CoverageSearchEnv,
    observations: list[dict[str, Any]],
    available_actions: list[np.ndarray],
    *,
    device: torch.device | str,
) -> list[int]:
    """Return greedy masked actions for MAPPO or HGS policies."""
    action_masks = np.stack(available_actions)
    if isinstance(policy, HGSHierarchicalPolicy):
        batch = obs_batch_to_graph_tensors(
            observations,
            env.get_comm_graph().adjacency_matrix,
            action_masks=action_masks,
            device=device,
        )
        with torch.no_grad():
            logits = policy(
                batch["local_patch"],
                batch["self_state"],
                batch["candidate_features"],
                batch["neighbor_summary"],
                batch["adjacency"],
                batch["action_mask"],
            )
        return torch.argmax(logits, dim=-1).squeeze(0).cpu().numpy().astype(int).tolist()

    if isinstance(policy, MAPPOActor):
        batch = obs_batch_to_tensors(observations, device=device)
        mask = torch.as_tensor(action_masks, dtype=torch.bool, device=device)
        with torch.no_grad():
            logits = policy(
                batch["local_patch"],
                batch["self_state"],
                batch["candidate_features"],
                batch["neighbor_summary"],
                mask,
            )
        return torch.argmax(logits, dim=-1).cpu().numpy().astype(int).tolist()

    raise TypeError("unsupported neural policy type")


def _episode_metrics(
    *,
    env: CoverageSearchEnv,
    final_state: dict[str, Any],
    episode_return: float,
    repeated_coverage_count: float,
    time_to_first_detection: int | None,
    steps: int,
    initial_energy: float,
) -> dict[str, float | int]:
    """Compute the requested per-episode evaluation metrics."""
    metrics = env.get_metrics()
    obstacle_map = final_state["obstacle_map"].astype(np.bool_)
    no_fly_map = final_state["no_fly_map"].astype(np.bool_)
    valid_map = ~(obstacle_map | no_fly_map)
    coverage_map = final_state["coverage_map"].astype(np.float64)
    priority_map = final_state["priority_map"].astype(np.float64)
    age_map = final_state["age_map"].astype(np.float64)
    valid_count = max(1, int(np.sum(valid_map)))
    weighted_denominator = float(np.sum(priority_map[valid_map]))
    weighted_coverage = (
        0.0
        if weighted_denominator <= 0.0
        else float(np.sum(priority_map[valid_map] * coverage_map[valid_map]) / weighted_denominator)
    )
    target_count = max(1, int(len(final_state["target_positions"])))
    detected_targets = int(metrics["detected_targets"])
    age_values = age_map[valid_map]
    final_energy = float(np.sum(final_state["energy"]))
    return {
        "episode_return": float(episode_return),
        "coverage_ratio": float(metrics["coverage_ratio"]),
        "weighted_coverage_ratio": weighted_coverage,
        "repeated_coverage_ratio": float(
            repeated_coverage_count / max(1, valid_count * max(1, steps))
        ),
        "target_detection_rate": float(detected_targets / target_count),
        "time_to_first_detection": -1 if time_to_first_detection is None else int(time_to_first_detection),
        "detected_targets": detected_targets,
        "belief_entropy": float(
            compute_belief_entropy(final_state["belief_map"], valid_map)
        ),
        "weighted_aoi": float(metrics["weighted_aoi"]),
        "mean_cell_age": float(np.mean(age_values)) if age_values.size else 0.0,
        "max_cell_age": float(np.max(age_values)) if age_values.size else 0.0,
        "connectivity_ratio": float(metrics["connectivity_ratio"]),
        "isolated_agents": int(env.get_comm_graph().num_isolated_uavs),
        "collision_count": int(metrics["collision_count"]),
        "no_fly_violation_count": int(metrics["no_fly_violation_count"]),
        "near_miss_count": int(metrics["near_miss_count"]),
        "safety_interventions": int(metrics["safety_interventions"]),
        "energy_consumption": float(initial_energy - final_energy),
        "mission_success": int(metrics["mission_success"]),
    }


def _build_summary(
    *,
    rows: list[dict[str, Any]],
    method: str,
    config_path: str | Path | None,
    checkpoint_path: Path | None,
    num_seeds: int,
    num_episodes: int,
    env_config: CoverageSearchEnvConfig,
    map_type: str,
) -> dict[str, Any]:
    """Aggregate per-episode rows into a JSON-serializable summary."""
    summary: dict[str, Any] = {
        "method": method,
        "config": None if config_path in (None, "") else str(config_path),
        "checkpoint": None if checkpoint_path is None else str(checkpoint_path),
        "num_seeds": int(num_seeds),
        "num_episodes": int(num_episodes),
        "map_type": map_type,
        "num_agents": int(env_config.map_config.num_uavs),
        "packet_loss": float(env_config.packet_loss_prob),
        "comm_radius": float(env_config.comm_radius),
        "safety_shield_enabled": bool(env_config.safety_shield_enabled),
    }
    for metric in EVAL_METRIC_COLUMNS:
        values = np.asarray([float(row[metric]) for row in rows], dtype=np.float64)
        summary[f"mean_{metric}"] = float(np.mean(values)) if values.size else 0.0
        summary[f"std_{metric}"] = float(np.std(values)) if values.size else 0.0
    return summary


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write per-episode evaluation rows to CSV."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    base_fieldnames = list(
        dict.fromkeys((*EPISODE_ID_COLUMNS, "episode_seed", *EVAL_METRIC_COLUMNS))
    )
    extra_fieldnames = [key for key in rows[0].keys() if key not in base_fieldnames]
    fieldnames = extra_fieldnames + base_fieldnames
    with path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _load_policy_checkpoint(
    policy: Policy,
    path: Path,
    *,
    method: str,
    device: torch.device | str,
) -> None:
    """Load a policy state dict from common checkpoint formats."""
    if not isinstance(policy, torch.nn.Module):
        return
    payload = torch.load(path, map_location=device)
    state_dict = _extract_state_dict(payload, method)
    policy.load_state_dict(state_dict)


def _extract_state_dict(payload: Any, method: str) -> dict[str, torch.Tensor]:
    """Extract a PyTorch state dict from a checkpoint payload."""
    if not isinstance(payload, dict):
        raise ValueError("checkpoint must contain a state dict or checkpoint dictionary")
    preferred_keys = (
        ("actor_state_dict", "state_dict", "model_state_dict")
        if method == "mappo"
        else ("policy_state_dict", "actor_state_dict", "state_dict", "model_state_dict")
    )
    for key in preferred_keys:
        value = payload.get(key)
        if isinstance(value, dict):
            return value
    if payload and all(torch.is_tensor(value) for value in payload.values()):
        return payload
    raise ValueError("checkpoint does not contain a compatible policy state dict")


def _repeated_coverage_from_info(env: CoverageSearchEnv, info: dict[str, Any]) -> float:
    """Recover repeated coverage count from reward diagnostics."""
    weight = float(env.config.reward.repeated_coverage)
    if weight <= 0.0:
        return 0.0
    component = float(info["reward_components"].get("repeated_coverage_penalty", 0.0))
    return max(0.0, -component / weight)


def _default_config_values(map_type: str) -> dict[str, Any]:
    """Return small deterministic defaults for evaluation."""
    if map_type == "open":
        return {
            **_shared_config_values(),
            "height": 10,
            "width": 10,
            "obstacle_count": 0,
            "no_fly_zone_count": 0,
            "priority_zones": (),
            "num_uavs": 2,
            "num_targets": 1,
        }
    if map_type != "urban":
        raise ValueError("map_type must be 'urban' or 'open'")
    return {
        **_shared_config_values(),
        "height": 12,
        "width": 12,
        "obstacle_count": 2,
        "obstacle_size_range": (1, 2),
        "no_fly_zone_count": 1,
        "no_fly_zone_size_range": (1, 2),
        "priority_zones": (
            PriorityZoneConfig(name="high", weight=2.0, count=1, size_range=(2, 2)),
        ),
        "num_uavs": 3,
        "num_targets": 2,
    }


def _shared_config_values() -> dict[str, Any]:
    """Return defaults shared by map presets and config-file loading."""
    return {
        "height": 12,
        "width": 12,
        "obstacle_count": 0,
        "obstacle_size_range": (1, 2),
        "no_fly_zone_count": 0,
        "no_fly_zone_size_range": (1, 2),
        "priority_zones": (),
        "normal_priority": 1.0,
        "num_uavs": 3,
        "num_targets": 1,
        "max_placement_attempts": 1_000,
        "k_candidates": 6,
        "sensing_radius": 1.5,
        "min_uav_distance": 1.0,
        "max_steps": 32,
        "local_patch_radius": 2,
        "comm_radius": 6.0,
        "packet_loss_prob": 0.0,
        "initial_energy": 50.0,
        "energy_cost_per_step": 0.1,
        "safety_shield_enabled": True,
    }


def _read_env_config_values(path: Path) -> dict[str, Any]:
    """Parse the simple YAML subset used by `configs/env_urban.yaml`."""
    values = _shared_config_values()
    section: str | None = None
    in_priority_zones = False
    current_zone: dict[str, Any] | None = None
    zones: list[PriorityZoneConfig] = []

    for raw_line in path.read_text().splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        if not line.startswith(" ") and stripped.endswith(":"):
            if current_zone is not None:
                zones.append(_priority_zone_from_dict(current_zone))
                current_zone = None
            section = stripped[:-1]
            in_priority_zones = False
            continue
        if section == "priority" and stripped == "zones:":
            in_priority_zones = True
            continue
        if section == "priority" and in_priority_zones:
            if stripped.startswith("- name:"):
                if current_zone is not None:
                    zones.append(_priority_zone_from_dict(current_zone))
                current_zone = {"name": _parse_scalar(stripped.split(":", 1)[1].strip())}
                continue
            if current_zone is not None and ":" in stripped:
                key, value = stripped.split(":", 1)
                current_zone[key.strip()] = _parse_scalar(value.strip())
            continue
        if ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        _apply_config_scalar(values, section, key.strip(), _parse_scalar(value.strip()))

    if current_zone is not None:
        zones.append(_priority_zone_from_dict(current_zone))
    if zones:
        values["priority_zones"] = tuple(zones)
    return values


def _apply_config_scalar(
    values: dict[str, Any],
    section: str | None,
    key: str,
    value: Any,
) -> None:
    """Map parsed YAML keys onto `build_eval_env_config` values."""
    if section == "map" and key in {"height", "width"}:
        values[key] = int(value)
    elif section == "obstacles":
        if key == "count":
            values["obstacle_count"] = int(value)
        elif key == "size_range":
            values["obstacle_size_range"] = tuple(value)
    elif section == "no_fly_zones":
        if key == "count":
            values["no_fly_zone_count"] = int(value)
        elif key == "size_range":
            values["no_fly_zone_size_range"] = tuple(value)
    elif section == "priority" and key == "normal_weight":
        values["normal_priority"] = float(value)
    elif section == "entities":
        if key == "num_uavs":
            values["num_uavs"] = int(value)
        elif key == "num_targets":
            values["num_targets"] = int(value)
    elif section == "safety" and key == "safety_shield_enabled":
        values["safety_shield_enabled"] = bool(value)
    elif section == "generation" and key == "max_placement_attempts":
        values["max_placement_attempts"] = int(value)


def _priority_zone_from_dict(data: dict[str, Any]) -> PriorityZoneConfig:
    """Build a priority zone config from parsed YAML values."""
    return PriorityZoneConfig(
        name=str(data["name"]),
        weight=float(data["weight"]),
        count=int(data["count"]),
        size_range=tuple(data["size_range"]),
    )


def _parse_scalar(value: str) -> Any:
    """Parse a small YAML scalar/list subset."""
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if value.startswith("[") and value.endswith("]"):
        return [
            _parse_scalar(part.strip())
            for part in value[1:-1].split(",")
            if part.strip()
        ]
    try:
        if any(marker in value for marker in (".", "e", "E")):
            return float(value)
        return int(value)
    except ValueError:
        return value.strip("\"'")


def _parse_bool(value: str | bool) -> bool:
    """Parse CLI boolean values."""
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError("expected a boolean value")


def _base_method(name: str) -> str:
    """Return a supported base method from a method or legacy variant name."""
    if name in SUPPORTED_METHODS:
        return name
    if name in POLICY_VARIANTS:
        return POLICY_VARIANTS[name][0]
    raise ValueError(f"unsupported method: {name}")


def _parse_policy_variant(name: str) -> tuple[str, bool]:
    """Return base policy and shield mode for a legacy variant name."""
    if name not in POLICY_VARIANTS:
        raise ValueError("policy variant must be one of: " + ", ".join(sorted(POLICY_VARIANTS)))
    return POLICY_VARIANTS[name]


def _validate_method(method: str) -> None:
    """Validate a method name."""
    if method not in SUPPORTED_METHODS:
        raise ValueError("method must be one of: " + ", ".join(SUPPORTED_METHODS))


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", "--policy", default="random", choices=SUPPORTED_METHODS)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--num-seeds", type=int, default=1)
    parser.add_argument("--num-episodes", "--episodes", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=Path("results/evaluation"))
    parser.add_argument("--packet-loss", type=float, default=None)
    parser.add_argument("--comm-radius", type=float, default=None)
    parser.add_argument("--num-agents", type=int, default=None)
    parser.add_argument("--map-type", default="urban", choices=("urban", "open"))
    parser.add_argument("--safety-shield-enabled", type=_parse_bool, default=True)
    parser.add_argument(
        "--compare-ablation",
        action="store_true",
        help="Evaluate legacy MAPPO/HGS variants with and without the safety shield.",
    )
    parser.add_argument(
        "--variants",
        default="mappo,mappo_safety,hgs_marl,hgs_marl_no_safety",
        help="Comma-separated variants for --compare-ablation.",
    )
    parser.add_argument("--metrics-path", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.compare_ablation:
        rows = evaluate_variants(
            variants=[variant.strip() for variant in args.variants.split(",") if variant.strip()],
            episodes=args.num_episodes,
            seed=0,
            metrics_path=args.metrics_path
            or args.output_dir / "safety_ablation_episodes.csv",
        )
        for row in rows:
            print(
                f"variant={row['variant']} episode_return={row['episode_return']:.3f} "
                f"coverage={row['coverage_ratio']:.3f} mission_success={row['mission_success']}"
            )
        return

    result = run_evaluation(
        method=args.method,
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        num_seeds=args.num_seeds,
        num_episodes=args.num_episodes,
        output_dir=args.output_dir,
        packet_loss=args.packet_loss,
        comm_radius=args.comm_radius,
        num_agents=args.num_agents,
        map_type=args.map_type,
        safety_shield_enabled=args.safety_shield_enabled,
    )
    summary = result["summary"]
    print(
        f"method={args.method} episodes={len(result['rows'])} "
        f"mean_return={summary['mean_episode_return']:.3f} "
        f"mean_coverage={summary['mean_coverage_ratio']:.3f}"
    )
    print(f"csv={result['episode_csv']}")
    print(f"json={result['summary_json']}")


if __name__ == "__main__":
    main()
