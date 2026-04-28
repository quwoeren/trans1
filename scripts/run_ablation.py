"""Run systematic evaluation ablations for the first HGS-MARL paper."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass, replace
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
from envs.coverage_search_env import CoverageSearchEnv, CoverageSearchEnvConfig
from scripts.evaluate import (
    EVAL_METRIC_COLUMNS,
    Policy,
    _build_summary,
    _episode_metrics,
    _repeated_coverage_from_info,
    _write_csv,
    build_eval_env_config,
    make_policy,
)

REQUIRED_PAPER_VARIANTS = (
    "mappo",
    "mappo_safety_shield",
    "hgs_marl",
    "hgs_marl_without_graph_communication",
    "hgs_marl_without_age_map",
    "hgs_marl_without_belief_map",
    "hgs_marl_without_safety_shield",
    "hgs_marl_full_communication",
    "hgs_marl_no_communication",
)

BASELINE_VARIANTS = (
    "random",
    "greedy_coverage",
    "frontier_search",
    "lawn_mower",
)


@dataclass(frozen=True)
class AblationSpec:
    """Explicit method and input overrides for one ablation variant."""

    name: str
    method: str
    safety_shield_enabled: bool
    graph_mode: str = "physical"
    comm_mode: str = "base"
    disable_age_map: bool = False
    disable_belief_map: bool = False
    checkpoint_key: str | None = None
    description: str = ""

    def overrides(self) -> dict[str, Any]:
        """Return JSON-serializable explicit overrides."""
        return asdict(self)


ABLATION_SPECS: dict[str, AblationSpec] = {
    "mappo": AblationSpec(
        name="mappo",
        method="mappo",
        safety_shield_enabled=False,
        checkpoint_key="mappo",
        description="MAPPO actor without the environment safety shield.",
    ),
    "mappo_safety_shield": AblationSpec(
        name="mappo_safety_shield",
        method="mappo",
        safety_shield_enabled=True,
        checkpoint_key="mappo",
        description="MAPPO actor with safety shield enabled.",
    ),
    "hgs_marl": AblationSpec(
        name="hgs_marl",
        method="hgs_marl",
        safety_shield_enabled=True,
        checkpoint_key="hgs",
        description="Full HGS-MARL policy with physical communication graph.",
    ),
    "hgs_marl_without_graph_communication": AblationSpec(
        name="hgs_marl_without_graph_communication",
        method="hgs_marl",
        safety_shield_enabled=True,
        graph_mode="self_only",
        checkpoint_key="hgs",
        description="HGS-MARL with neighbor message passing removed.",
    ),
    "hgs_marl_without_age_map": AblationSpec(
        name="hgs_marl_without_age_map",
        method="hgs_marl",
        safety_shield_enabled=True,
        disable_age_map=True,
        checkpoint_key="hgs",
        description="HGS-MARL with age-map observation channels/features zeroed.",
    ),
    "hgs_marl_without_belief_map": AblationSpec(
        name="hgs_marl_without_belief_map",
        method="hgs_marl",
        safety_shield_enabled=True,
        disable_belief_map=True,
        checkpoint_key="hgs",
        description="HGS-MARL with target-belief observation channels/features zeroed.",
    ),
    "hgs_marl_without_safety_shield": AblationSpec(
        name="hgs_marl_without_safety_shield",
        method="hgs_marl",
        safety_shield_enabled=False,
        checkpoint_key="hgs",
        description="HGS-MARL with environment safety shield disabled.",
    ),
    "hgs_marl_full_communication": AblationSpec(
        name="hgs_marl_full_communication",
        method="hgs_marl",
        safety_shield_enabled=True,
        graph_mode="full",
        comm_mode="full",
        checkpoint_key="hgs",
        description="HGS-MARL with all-to-all communication.",
    ),
    "hgs_marl_no_communication": AblationSpec(
        name="hgs_marl_no_communication",
        method="hgs_marl",
        safety_shield_enabled=True,
        graph_mode="none",
        comm_mode="none",
        checkpoint_key="hgs",
        description="HGS-MARL with no communication links.",
    ),
    "random": AblationSpec(
        name="random",
        method="random",
        safety_shield_enabled=True,
        description="Random non-learning baseline.",
    ),
    "greedy_coverage": AblationSpec(
        name="greedy_coverage",
        method="greedy_coverage",
        safety_shield_enabled=True,
        description="Greedy coverage non-learning baseline.",
    ),
    "frontier_search": AblationSpec(
        name="frontier_search",
        method="frontier_search",
        safety_shield_enabled=True,
        description="Frontier search non-learning baseline.",
    ),
    "lawn_mower": AblationSpec(
        name="lawn_mower",
        method="lawn_mower",
        safety_shield_enabled=True,
        description="Lawn-mower non-learning baseline.",
    ),
}


def run_ablation(
    *,
    config_path: str | Path | None,
    output_dir: str | Path,
    variants: Sequence[str] | None = None,
    num_seeds: int = 1,
    num_episodes: int = 1,
    packet_loss: float | None = None,
    comm_radius: float | None = None,
    num_agents: int | None = None,
    map_type: str = "urban",
    mappo_checkpoint: str | Path | None = None,
    hgs_checkpoint: str | Path | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run configured ablation variants and save per-variant and summary files."""
    if num_seeds <= 0:
        raise ValueError("num_seeds must be positive")
    if num_episodes <= 0:
        raise ValueError("num_episodes must be positive")

    selected_variants = tuple(REQUIRED_PAPER_VARIANTS if variants is None else variants)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    variant_results: dict[str, dict[str, Any]] = {}

    for variant_name in selected_variants:
        spec = _get_spec(variant_name)
        variant_dir = output_path / spec.name
        variant_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = _checkpoint_for_spec(
            spec,
            mappo_checkpoint=mappo_checkpoint,
            hgs_checkpoint=hgs_checkpoint,
        )
        env_config = _env_config_for_spec(
            spec,
            config_path=config_path,
            packet_loss=packet_loss,
            comm_radius=comm_radius,
            num_agents=num_agents,
            map_type=map_type,
        )
        placeholder_model = int(spec.checkpoint_key is not None and checkpoint is None)
        overrides = {
            **spec.overrides(),
            "packet_loss": float(env_config.packet_loss_prob),
            "comm_radius": float(env_config.comm_radius),
            "num_agents": int(env_config.map_config.num_uavs),
            "map_type": map_type,
            "checkpoint": None if checkpoint is None else str(checkpoint),
            "placeholder_model": placeholder_model,
            "retraining": False,
        }
        (variant_dir / "overrides.json").write_text(
            json.dumps(overrides, indent=2, sort_keys=True)
        )

        rows = _run_variant(
            spec=spec,
            env_config=env_config,
            checkpoint=checkpoint,
            num_seeds=num_seeds,
            num_episodes=num_episodes,
            map_type=map_type,
            device=device,
        )
        episodes_csv = variant_dir / "episodes.csv"
        _write_csv(episodes_csv, rows)

        summary = _build_summary(
            rows=rows,
            method=spec.method,
            config_path=config_path,
            checkpoint_path=checkpoint,
            num_seeds=num_seeds,
            num_episodes=num_episodes,
            env_config=env_config,
            map_type=map_type,
        )
        summary.update(
            {
                "variant": spec.name,
                "description": spec.description,
                "placeholder_model": bool(placeholder_model),
                "overrides": overrides,
            }
        )
        summary_json = variant_dir / "summary.json"
        summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True))
        summary_rows.append(_summary_csv_row(summary, spec, overrides))
        variant_results[spec.name] = {
            "episodes_csv": episodes_csv,
            "summary_json": summary_json,
            "overrides_json": variant_dir / "overrides.json",
            "rows": rows,
            "summary": summary,
        }

    summary_csv = output_path / "summary.csv"
    _write_summary_csv(summary_csv, summary_rows)
    return {
        "summary_csv": summary_csv,
        "variants": variant_results,
        "summary_rows": summary_rows,
    }


def _run_variant(
    *,
    spec: AblationSpec,
    env_config: CoverageSearchEnvConfig,
    checkpoint: Path | None,
    num_seeds: int,
    num_episodes: int,
    map_type: str,
    device: torch.device | str,
) -> list[dict[str, Any]]:
    """Run every seed/episode for one ablation specification."""
    rows: list[dict[str, Any]] = []
    for seed in range(num_seeds):
        for episode in range(num_episodes):
            episode_seed = seed * 10_000 + episode
            torch.manual_seed(episode_seed)
            env = CoverageSearchEnv(env_config)
            observations, _, _ = env.reset(seed=episode_seed)
            policy_obs = _transform_observations(observations, spec)
            policy = make_policy(
                spec.method,
                policy_obs[0],
                seed=episode_seed,
                checkpoint=checkpoint,
                device=device,
            )
            rows.append(
                _run_variant_episode(
                    env=env,
                    policy=policy,
                    spec=spec,
                    seed=seed,
                    episode=episode,
                    episode_seed=episode_seed,
                    initial_obs=observations,
                    map_type=map_type,
                    device=device,
                )
            )
    return rows


def _run_variant_episode(
    *,
    env: CoverageSearchEnv,
    policy: Policy,
    spec: AblationSpec,
    seed: int,
    episode: int,
    episode_seed: int,
    initial_obs: list[dict[str, Any]],
    map_type: str,
    device: torch.device | str,
) -> dict[str, Any]:
    """Run one ablation episode with observation and graph overrides."""
    observations = initial_obs
    terminated = False
    truncated = False
    episode_return = 0.0
    repeated_coverage_count = 0.0
    steps = 0
    initial_state = env.get_state()
    initial_energy = float(np.sum(initial_state["energy"]))
    first_detection: int | None = (
        0 if int(env.get_metrics()["detected_targets"]) > 0 else None
    )

    while not terminated and not truncated:
        policy_obs = _transform_observations(observations, spec)
        actions = _select_variant_actions(policy, env, policy_obs, spec, device=device)
        observations, _, reward, terminated, truncated, info = env.step(actions)
        episode_return += float(reward)
        steps += 1
        if first_detection is None and int(env.get_metrics()["detected_targets"]) > 0:
            first_detection = steps
        repeated_coverage_count += _repeated_coverage_from_info(env, info)

    final_state = env.get_state()
    return {
        "variant": spec.name,
        "method": spec.method,
        "seed": int(seed),
        "episode": int(episode),
        "episode_seed": int(episode_seed),
        "map_type": map_type,
        "num_agents": int(env.num_agents),
        "packet_loss": float(env.config.packet_loss_prob),
        "comm_radius": float(env.config.comm_radius),
        "safety_shield_enabled": int(env.config.safety_shield_enabled),
        **_episode_metrics(
            env=env,
            final_state=final_state,
            episode_return=episode_return,
            repeated_coverage_count=repeated_coverage_count,
            time_to_first_detection=first_detection,
            steps=steps,
            initial_energy=initial_energy,
        ),
    }


def _select_variant_actions(
    policy: Policy,
    env: CoverageSearchEnv,
    observations: list[dict[str, Any]],
    spec: AblationSpec,
    *,
    device: torch.device | str,
) -> list[int]:
    """Select actions while applying graph overrides for HGS-MARL variants."""
    available_actions = [
        env.get_avail_actions(agent_id) for agent_id in range(env.num_agents)
    ]
    if hasattr(policy, "act_batch") and not isinstance(policy, torch.nn.Module):
        return policy.act_batch(observations, available_actions)

    action_masks = np.stack(available_actions)
    if isinstance(policy, HGSHierarchicalPolicy):
        batch = obs_batch_to_graph_tensors(
            observations,
            _adjacency_for_spec(env, spec),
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

    raise TypeError("unsupported policy type")


def _transform_observations(
    observations: list[dict[str, Any]],
    spec: AblationSpec,
) -> list[dict[str, Any]]:
    """Apply observation-feature ablations without mutating environment state."""
    transformed: list[dict[str, Any]] = []
    for obs in observations:
        local_patch = obs["local_patch"].copy()
        candidate_features = obs["candidate_features"].copy()
        if spec.disable_age_map:
            local_patch[3, :, :] = 0.0
            candidate_features[:, 3] = 0.0
        if spec.disable_belief_map:
            local_patch[4, :, :] = 0.0
            candidate_features[:, 4] = 0.0
        transformed.append(
            {
                **obs,
                "local_patch": local_patch,
                "candidate_features": candidate_features,
            }
        )
    return transformed


def _adjacency_for_spec(env: CoverageSearchEnv, spec: AblationSpec) -> np.ndarray:
    """Return the communication adjacency used by the HGS policy."""
    base = env.get_comm_graph().adjacency_matrix.astype(np.float32, copy=True)
    num_agents = base.shape[0]
    if spec.graph_mode == "physical":
        return base
    if spec.graph_mode in {"self_only", "none"}:
        return np.zeros_like(base, dtype=np.float32)
    if spec.graph_mode == "full":
        adjacency = np.ones_like(base, dtype=np.float32)
        np.fill_diagonal(adjacency, 0.0)
        return adjacency
    raise ValueError(f"unknown graph_mode: {spec.graph_mode}")


def _env_config_for_spec(
    spec: AblationSpec,
    *,
    config_path: str | Path | None,
    packet_loss: float | None,
    comm_radius: float | None,
    num_agents: int | None,
    map_type: str,
) -> CoverageSearchEnvConfig:
    """Build environment config and apply explicit communication ablation overrides."""
    env_config = build_eval_env_config(
        config_path=config_path,
        packet_loss=packet_loss,
        comm_radius=comm_radius,
        num_agents=num_agents,
        map_type=map_type,
        safety_shield_enabled=spec.safety_shield_enabled,
    )
    if spec.comm_mode == "base":
        return env_config
    if spec.comm_mode == "none":
        return replace(env_config, comm_radius=0.0)
    if spec.comm_mode == "full":
        height = env_config.map_config.height
        width = env_config.map_config.width
        full_radius = float(2.0 * np.hypot(height, width))
        return replace(env_config, comm_radius=full_radius, packet_loss_prob=0.0)
    raise ValueError(f"unknown comm_mode: {spec.comm_mode}")


def _checkpoint_for_spec(
    spec: AblationSpec,
    *,
    mappo_checkpoint: str | Path | None,
    hgs_checkpoint: str | Path | None,
) -> Path | None:
    """Return the checkpoint path for a model variant, if provided."""
    if spec.checkpoint_key == "mappo" and mappo_checkpoint not in (None, ""):
        return Path(mappo_checkpoint)
    if spec.checkpoint_key == "hgs" and hgs_checkpoint not in (None, ""):
        return Path(hgs_checkpoint)
    return None


def _summary_csv_row(
    summary: dict[str, Any],
    spec: AblationSpec,
    overrides: dict[str, Any],
) -> dict[str, Any]:
    """Flatten one variant summary for root comparison CSV."""
    row = {
        "variant": spec.name,
        "method": spec.method,
        "description": spec.description,
        "checkpoint": overrides["checkpoint"] or "",
        "placeholder_model": int(overrides["placeholder_model"]),
        "safety_shield_enabled": int(spec.safety_shield_enabled),
        "graph_mode": spec.graph_mode,
        "comm_mode": spec.comm_mode,
        "disable_age_map": int(spec.disable_age_map),
        "disable_belief_map": int(spec.disable_belief_map),
    }
    for key, value in summary.items():
        if key.startswith("mean_") or key.startswith("std_"):
            row[key] = value
    return row


def _write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write the root ablation comparison CSV."""
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _get_spec(name: str) -> AblationSpec:
    """Return one known ablation spec."""
    if name not in ABLATION_SPECS:
        raise ValueError("unknown ablation variant: " + name)
    return ABLATION_SPECS[name]


def _parse_variants(value: str | None, *, include_baselines: bool) -> tuple[str, ...]:
    """Parse CLI variant selection."""
    if value:
        variants = tuple(item.strip() for item in value.split(",") if item.strip())
    else:
        variants = REQUIRED_PAPER_VARIANTS
    if include_baselines:
        variants = tuple(dict.fromkeys((*variants, *BASELINE_VARIANTS)))
    return variants


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/env_urban.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/ablation"))
    parser.add_argument("--variants", default=None, help="Comma-separated variant names.")
    parser.add_argument("--include-baselines", action="store_true")
    parser.add_argument("--num-seeds", type=int, default=1)
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--packet-loss", type=float, default=None)
    parser.add_argument("--comm-radius", type=float, default=None)
    parser.add_argument("--num-agents", type=int, default=None)
    parser.add_argument("--map-type", choices=("urban", "open"), default="urban")
    parser.add_argument("--mappo-checkpoint", type=Path, default=None)
    parser.add_argument("--hgs-checkpoint", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    result = run_ablation(
        config_path=args.config,
        output_dir=args.output_dir,
        variants=_parse_variants(args.variants, include_baselines=args.include_baselines),
        num_seeds=args.num_seeds,
        num_episodes=args.num_episodes,
        packet_loss=args.packet_loss,
        comm_radius=args.comm_radius,
        num_agents=args.num_agents,
        map_type=args.map_type,
        mappo_checkpoint=args.mappo_checkpoint,
        hgs_checkpoint=args.hgs_checkpoint,
        device=args.device,
    )
    print(f"summary_csv={result['summary_csv']}")
    for row in result["summary_rows"]:
        print(
            f"variant={row['variant']} method={row['method']} "
            f"mean_return={float(row['mean_episode_return']):.3f} "
            f"mean_coverage={float(row['mean_coverage_ratio']):.3f}"
        )


if __name__ == "__main__":
    main()
