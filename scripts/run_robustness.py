"""Run robustness evaluations over communication, map, target, and dropout settings."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from envs.coverage_search_env import CoverageSearchEnv, CoverageSearchEnvConfig
from envs.map_generator import MapGenerationConfig
from scripts.evaluate import (
    EVAL_METRIC_COLUMNS,
    _build_summary,
    _run_episode,
    _write_csv,
    build_eval_env_config,
    make_policy,
)

PACKET_LOSS_VALUES = (0.0, 0.1, 0.3, 0.5)
COMM_RADIUS_VALUES = {
    "short": 3.0,
    "medium": 6.0,
    "long": 10.0,
}
OBSTACLE_DENSITY_VALUES = ("low", "medium", "high")
TARGET_DENSITY_VALUES = ("low", "medium", "high")
AGENT_DROPOUT_VALUES = (0, 1, 2)
UNSEEN_MAP_SEEDS = (1000, 2000, 3000)

DEFAULT_METHODS = ("random", "greedy_coverage", "mappo", "hgs_marl")


@dataclass(frozen=True)
class RobustnessSetting:
    """One robustness evaluation setting."""

    packet_loss: float
    comm_radius_label: str
    comm_radius: float
    obstacle_density: str
    target_density: str
    agent_dropout_count: int
    map_seed: int

    @property
    def setting_id(self) -> str:
        """Return a path-safe setting identifier."""
        loss = str(self.packet_loss).replace(".", "p")
        return (
            f"pl{loss}_comm-{self.comm_radius_label}_obs-{self.obstacle_density}_"
            f"target-{self.target_density}_drop{self.agent_dropout_count}_seed{self.map_seed}"
        )

    def as_dict(self) -> dict[str, float | int | str]:
        """Return JSON-serializable setting fields."""
        return asdict(self)


def build_robustness_settings(*, quick: bool = False) -> list[RobustnessSetting]:
    """Build robustness settings, using a small representative subset in quick mode."""
    if quick:
        return [
            RobustnessSetting(
                packet_loss=0.0,
                comm_radius_label="medium",
                comm_radius=COMM_RADIUS_VALUES["medium"],
                obstacle_density="medium",
                target_density="medium",
                agent_dropout_count=0,
                map_seed=UNSEEN_MAP_SEEDS[0],
            ),
            RobustnessSetting(
                packet_loss=0.5,
                comm_radius_label="short",
                comm_radius=COMM_RADIUS_VALUES["short"],
                obstacle_density="high",
                target_density="medium",
                agent_dropout_count=1,
                map_seed=UNSEEN_MAP_SEEDS[0] + 1,
            ),
        ]

    settings: list[RobustnessSetting] = []
    for packet_loss, (radius_label, radius), obstacle_density, target_density, dropout, map_seed in product(
        PACKET_LOSS_VALUES,
        COMM_RADIUS_VALUES.items(),
        OBSTACLE_DENSITY_VALUES,
        TARGET_DENSITY_VALUES,
        AGENT_DROPOUT_VALUES,
        UNSEEN_MAP_SEEDS,
    ):
        settings.append(
            RobustnessSetting(
                packet_loss=float(packet_loss),
                comm_radius_label=radius_label,
                comm_radius=float(radius),
                obstacle_density=obstacle_density,
                target_density=target_density,
                agent_dropout_count=int(dropout),
                map_seed=int(map_seed),
            )
        )
    return settings


def run_robustness(
    *,
    methods: Sequence[str] = DEFAULT_METHODS,
    config_path: str | Path | None,
    output_dir: str | Path,
    quick: bool = False,
    num_seeds: int = 1,
    num_episodes: int = 1,
    num_agents: int | None = None,
    map_type: str = "urban",
    mappo_checkpoint: str | Path | None = None,
    hgs_checkpoint: str | Path | None = None,
    safety_shield_enabled: bool = True,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run robustness evaluations and save per-setting and combined metrics."""
    if num_seeds <= 0:
        raise ValueError("num_seeds must be positive")
    if num_episodes <= 0:
        raise ValueError("num_episodes must be positive")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    settings = build_robustness_settings(quick=quick)
    summary_rows: list[dict[str, Any]] = []
    setting_results: list[dict[str, Any]] = []

    for method in methods:
        for setting in settings:
            env_config = _env_config_for_setting(
                setting,
                config_path=config_path,
                num_agents=num_agents,
                map_type=map_type,
                safety_shield_enabled=safety_shield_enabled,
            )
            checkpoint = _checkpoint_for_method(
                method,
                mappo_checkpoint=mappo_checkpoint,
                hgs_checkpoint=hgs_checkpoint,
            )
            setting_dir = output_path / method / setting.setting_id
            setting_dir.mkdir(parents=True, exist_ok=True)
            setting_payload = {
                "method": method,
                "checkpoint": None if checkpoint is None else str(checkpoint),
                "placeholder_model": int(method in {"mappo", "hgs_marl"} and checkpoint is None),
                "quick": bool(quick),
                "effective_num_agents": int(env_config.map_config.num_uavs),
                "safety_shield_enabled": bool(env_config.safety_shield_enabled),
                **setting.as_dict(),
            }
            (setting_dir / "setting.json").write_text(
                json.dumps(setting_payload, indent=2, sort_keys=True)
            )

            rows = _run_setting(
                method=method,
                setting=setting,
                env_config=env_config,
                checkpoint=checkpoint,
                num_seeds=num_seeds,
                num_episodes=num_episodes,
                map_type=map_type,
                device=device,
            )
            episodes_csv = setting_dir / "episodes.csv"
            _write_csv(episodes_csv, rows)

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
            summary.update(setting_payload)
            summary_json = setting_dir / "summary.json"
            summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True))
            summary_rows.append(_summary_row(summary, setting_payload))
            setting_results.append(
                {
                    "method": method,
                    "setting": setting,
                    "setting_dir": setting_dir,
                    "episodes_csv": episodes_csv,
                    "summary_json": summary_json,
                    "setting_json": setting_dir / "setting.json",
                    "rows": rows,
                    "summary": summary,
                }
            )

    summary_csv = output_path / "robustness_summary.csv"
    _write_summary_csv(summary_csv, summary_rows)
    return {
        "summary_csv": summary_csv,
        "settings": setting_results,
        "summary_rows": summary_rows,
    }


def _run_setting(
    *,
    method: str,
    setting: RobustnessSetting,
    env_config: CoverageSearchEnvConfig,
    checkpoint: Path | None,
    num_seeds: int,
    num_episodes: int,
    map_type: str,
    device: str,
) -> list[dict[str, Any]]:
    """Run all seeds and episodes for one robustness setting."""
    rows: list[dict[str, Any]] = []
    for seed in range(num_seeds):
        for episode in range(num_episodes):
            episode_seed = int(setting.map_seed + seed * 10_000 + episode)
            env = CoverageSearchEnv(env_config)
            obs, _, _ = env.reset(seed=episode_seed)
            policy = make_policy(
                method,
                obs[0],
                seed=episode_seed,
                checkpoint=checkpoint,
                device=device,
            )
            row = _run_episode(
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
            rows.append(
                {
                    "setting_id": setting.setting_id,
                    **setting.as_dict(),
                    **row,
                }
            )
    return rows


def _env_config_for_setting(
    setting: RobustnessSetting,
    *,
    config_path: str | Path | None,
    num_agents: int | None,
    map_type: str,
    safety_shield_enabled: bool,
) -> CoverageSearchEnvConfig:
    """Build an environment config for one robustness setting."""
    base_agent_count = 3 if num_agents is None else int(num_agents)
    effective_agents = max(1, base_agent_count - int(setting.agent_dropout_count))
    env_config = build_eval_env_config(
        config_path=config_path,
        packet_loss=setting.packet_loss,
        comm_radius=setting.comm_radius,
        num_agents=effective_agents,
        map_type=map_type,
        safety_shield_enabled=safety_shield_enabled,
    )
    map_config = env_config.map_config
    obstacle_count = _obstacle_count_for_density(
        setting.obstacle_density,
        map_config.height,
        map_config.width,
    )
    target_count = _target_count_for_density(setting.target_density)
    return replace(
        env_config,
        map_config=replace(
            map_config,
            obstacle_count=obstacle_count,
            num_targets=target_count,
        ),
    )


def _obstacle_count_for_density(density: str, height: int, width: int) -> int:
    """Map obstacle density labels to rectangle counts."""
    area = max(1, height * width)
    if density == "low":
        return max(0, area // 180)
    if density == "medium":
        return max(1, area // 90)
    if density == "high":
        return max(2, area // 50)
    raise ValueError(f"unknown obstacle density: {density}")


def _target_count_for_density(density: str) -> int:
    """Map target density labels to target counts."""
    if density == "low":
        return 1
    if density == "medium":
        return 2
    if density == "high":
        return 4
    raise ValueError(f"unknown target density: {density}")


def _checkpoint_for_method(
    method: str,
    *,
    mappo_checkpoint: str | Path | None,
    hgs_checkpoint: str | Path | None,
) -> Path | None:
    """Return a checkpoint for a learning method if provided."""
    if method == "mappo" and mappo_checkpoint not in (None, ""):
        return Path(mappo_checkpoint)
    if method == "hgs_marl" and hgs_checkpoint not in (None, ""):
        return Path(hgs_checkpoint)
    return None


def _summary_row(
    summary: dict[str, Any],
    setting_payload: dict[str, Any],
) -> dict[str, Any]:
    """Flatten one setting summary for the combined CSV."""
    row = dict(setting_payload)
    for key, value in summary.items():
        if key.startswith("mean_") or key.startswith("std_"):
            row[key] = value
    return row


def _write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write combined robustness summary CSV."""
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


def _parse_methods(value: str) -> tuple[str, ...]:
    """Parse comma-separated methods."""
    methods = tuple(item.strip() for item in value.split(",") if item.strip())
    if not methods:
        raise argparse.ArgumentTypeError("at least one method is required")
    return methods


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


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", type=_parse_methods, default=DEFAULT_METHODS)
    parser.add_argument("--config", type=Path, default=Path("configs/env_urban.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/robustness"))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--num-seeds", type=int, default=1)
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--num-agents", type=int, default=None)
    parser.add_argument("--map-type", choices=("urban", "open"), default="urban")
    parser.add_argument("--mappo-checkpoint", type=Path, default=None)
    parser.add_argument("--hgs-checkpoint", type=Path, default=None)
    parser.add_argument("--safety-shield-enabled", type=_parse_bool, default=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    result = run_robustness(
        methods=args.methods,
        config_path=args.config,
        output_dir=args.output_dir,
        quick=args.quick,
        num_seeds=args.num_seeds,
        num_episodes=args.num_episodes,
        num_agents=args.num_agents,
        map_type=args.map_type,
        mappo_checkpoint=args.mappo_checkpoint,
        hgs_checkpoint=args.hgs_checkpoint,
        safety_shield_enabled=args.safety_shield_enabled,
        device=args.device,
    )
    print(f"robustness_summary={result['summary_csv']}")
    print(f"settings_evaluated={len(result['settings'])}")


if __name__ == "__main__":
    main()
