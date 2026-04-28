"""Run non-learning baselines on the lightweight coverage-search environment."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from baselines.frontier_search import FrontierSearchPolicy
from baselines.greedy_coverage import GreedyBeliefSearchPolicy, GreedyCoveragePolicy
from baselines.lawn_mower import LawnMowerPolicy
from baselines.random_policy import RandomPolicy
from envs.candidate_generator import CandidateGenerationConfig
from envs.coverage_search_env import CoverageSearchEnv, CoverageSearchEnvConfig
from envs.map_generator import MapGenerationConfig, PriorityZoneConfig


def build_default_env_config(max_steps: int = 100) -> CoverageSearchEnvConfig:
    """Build a small default environment config for baseline evaluation."""
    return CoverageSearchEnvConfig(
        map_config=MapGenerationConfig(
            height=20,
            width=20,
            obstacle_count=6,
            obstacle_size_range=(2, 4),
            no_fly_zone_count=2,
            no_fly_zone_size_range=(2, 4),
            priority_zones=(
                PriorityZoneConfig(name="high", weight=2.0, count=2, size_range=(3, 4)),
                PriorityZoneConfig(
                    name="critical", weight=3.0, count=1, size_range=(2, 3)
                ),
            ),
            num_uavs=4,
            num_targets=3,
        ),
        candidate_config=CandidateGenerationConfig(
            k_candidates=8,
            sensing_radius=2.0,
            min_uav_distance=1.0,
        ),
        max_steps=max_steps,
        sensing_radius=2.0,
        local_patch_radius=3,
        comm_radius=8.0,
        packet_loss_prob=0.05,
        initial_energy=100.0,
        energy_cost_per_step=0.1,
    )


def make_baselines(seed: int | None = None) -> list[Any]:
    """Create all non-learning baseline policies."""
    return [
        RandomPolicy(seed=seed),
        GreedyCoveragePolicy(),
        GreedyBeliefSearchPolicy(),
        FrontierSearchPolicy(),
        LawnMowerPolicy(),
    ]


def run_policy_episode(
    policy: Any,
    *,
    seed: int,
    env_config: CoverageSearchEnvConfig | None = None,
) -> dict[str, float | int | str]:
    """Run one policy for one seed and return final episode metrics."""
    config = build_default_env_config() if env_config is None else env_config
    env = CoverageSearchEnv(config)
    observations, _, _ = env.reset(seed=seed)
    total_reward = 0.0
    terminated = False
    truncated = False

    while not terminated and not truncated:
        available_actions = [
            env.get_avail_actions(agent_id) for agent_id in range(env.num_agents)
        ]
        actions = policy.act_batch(observations, available_actions)
        observations, _, reward, terminated, truncated, _ = env.step(actions)
        total_reward += reward

    metrics = env.get_metrics()
    return {
        "baseline": policy.name,
        "seed": int(seed),
        "total_reward": float(total_reward),
        **metrics,
    }


def run_baselines(
    *,
    seeds: list[int] | tuple[int, ...] | None = None,
    results_dir: str | Path = "results/baselines",
    env_config: CoverageSearchEnvConfig | None = None,
) -> dict[str, list[dict[str, float | int | str]]]:
    """Run every baseline for multiple seeds and save one CSV per baseline."""
    seed_values = list(range(5)) if seeds is None else list(seeds)
    output_dir = Path(results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, list[dict[str, float | int | str]]] = {}

    for prototype in make_baselines(seed=0):
        rows: list[dict[str, float | int | str]] = []
        for seed in seed_values:
            policy = RandomPolicy(seed=seed) if prototype.name == "random" else prototype
            rows.append(run_policy_episode(policy, seed=seed, env_config=env_config))
        results[prototype.name] = rows
        _write_csv(output_dir / f"{prototype.name}.csv", rows)

    _print_summary(results)
    return results


def _write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    """Write baseline metrics rows to CSV."""
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _print_summary(results: dict[str, list[dict[str, float | int | str]]]) -> None:
    """Print compact mean metrics for each baseline."""
    for baseline_name, rows in results.items():
        coverage = np.mean([float(row["coverage_ratio"]) for row in rows])
        reward = np.mean([float(row["total_reward"]) for row in rows])
        detected = np.mean([float(row["detected_targets"]) for row in rows])
        print(
            f"{baseline_name}: mean_coverage={coverage:.3f}, "
            f"mean_reward={reward:.3f}, mean_detected={detected:.2f}"
        )


def main() -> None:
    """CLI entry point for baseline evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5, help="Number of seeds to run.")
    parser.add_argument(
        "--max-steps", type=int, default=100, help="Maximum episode length."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/baselines"),
        help="Directory for baseline CSV metrics.",
    )
    args = parser.parse_args()
    run_baselines(
        seeds=list(range(args.seeds)),
        results_dir=args.results_dir,
        env_config=build_default_env_config(max_steps=args.max_steps),
    )


if __name__ == "__main__":
    main()
