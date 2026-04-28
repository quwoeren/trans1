"""Train the minimal HGS-MARL policy and save CSV metrics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from algorithms.hgs_marl.trainer import HGSMARLConfig, HGSMARLTrainer
from envs.candidate_generator import CandidateGenerationConfig
from envs.coverage_search_env import CoverageSearchEnvConfig
from envs.map_generator import MapGenerationConfig, PriorityZoneConfig


def default_env_config() -> CoverageSearchEnvConfig:
    """Return the default HGS-MARL training environment config."""
    return CoverageSearchEnvConfig(
        map_config=MapGenerationConfig(
            height=12,
            width=12,
            obstacle_count=2,
            obstacle_size_range=(1, 2),
            no_fly_zone_count=1,
            no_fly_zone_size_range=(1, 2),
            priority_zones=(
                PriorityZoneConfig(name="high", weight=2.0, count=1, size_range=(2, 2)),
            ),
            num_uavs=3,
            num_targets=2,
        ),
        candidate_config=CandidateGenerationConfig(
            k_candidates=6,
            sensing_radius=1.5,
            min_uav_distance=1.0,
        ),
        max_steps=32,
        sensing_radius=1.5,
        local_patch_radius=2,
        comm_radius=6.0,
        packet_loss_prob=0.0,
        initial_energy=50.0,
        energy_cost_per_step=0.1,
    )


def load_hgs_config(path: Path) -> HGSMARLConfig:
    """Load a small HGS-MARL YAML config with scalar `training` keys."""
    if not path.exists():
        return HGSMARLConfig()
    data = _parse_simple_yaml(path)
    training = data.get("training", {})
    return HGSMARLConfig(
        total_episodes=int(training.get("total_episodes", 5)),
        rollout_steps=int(training.get("rollout_steps", 32)),
        update_epochs=int(training.get("update_epochs", 2)),
        minibatch_size=int(training.get("minibatch_size", 32)),
        gamma=float(training.get("gamma", 0.99)),
        gae_lambda=float(training.get("gae_lambda", 0.95)),
        clip_coef=float(training.get("clip_coef", 0.2)),
        entropy_coef=float(training.get("entropy_coef", 0.01)),
        value_coef=float(training.get("value_coef", 0.5)),
        max_grad_norm=float(training.get("max_grad_norm", 0.5)),
        actor_lr=float(training.get("actor_lr", 3.0e-4)),
        critic_lr=float(training.get("critic_lr", 1.0e-3)),
        hidden_dim=int(training.get("hidden_dim", 64)),
        graph_layers=int(training.get("graph_layers", 1)),
        seed=int(training.get("seed", 0)),
        metrics_path=training.get("metrics_path", "results/hgs_marl/train_metrics.csv"),
        checkpoint_path=training.get("checkpoint_path", None),
        device=str(training.get("device", "cpu")),
    )


def _parse_simple_yaml(path: Path) -> dict[str, dict[str, Any]]:
    """Parse the simple nested scalar YAML used by `configs/hgs_marl.yaml`."""
    parsed: dict[str, dict[str, Any]] = {}
    current_section: str | None = None
    for raw_line in path.read_text().splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line:
            continue
        if not line.startswith(" ") and line.endswith(":"):
            current_section = line[:-1].strip()
            parsed[current_section] = {}
            continue
        if current_section is None or ":" not in line:
            continue
        key, value = line.strip().split(":", 1)
        parsed[current_section][key.strip()] = _parse_scalar(value.strip())
    return parsed


def _parse_scalar(value: str) -> Any:
    """Parse a YAML scalar subset."""
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        if any(marker in value for marker in (".", "e", "E")):
            return float(value)
        return int(value)
    except ValueError:
        return value.strip("\"'")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/hgs_marl.yaml"))
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--metrics-path", type=Path, default=None)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    args = parser.parse_args()

    config = load_hgs_config(args.config)
    if args.episodes is not None:
        config = HGSMARLConfig(**{**config.__dict__, "total_episodes": args.episodes})
    if args.metrics_path is not None:
        config = HGSMARLConfig(**{**config.__dict__, "metrics_path": args.metrics_path})
    if args.checkpoint_path is not None:
        config = HGSMARLConfig(**{**config.__dict__, "checkpoint_path": args.checkpoint_path})

    trainer = HGSMARLTrainer(env_config=default_env_config(), config=config)
    rows = trainer.train()
    for row in rows:
        print(
            f"episode={row['episode']} reward={row['reward']:.3f} "
            f"coverage={row['coverage_ratio']:.3f} detected={row['detected_targets']}"
        )


if __name__ == "__main__":
    main()
