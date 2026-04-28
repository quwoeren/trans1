"""Validate deterministic seeding for maps, policies, and rollout metrics."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from baselines.frontier_search import FrontierSearchPolicy
from baselines.greedy_coverage import GreedyCoveragePolicy
from baselines.random_policy import RandomPolicy
from envs.coverage_search_env import CoverageSearchEnv
from scripts.validate_env_invariants import build_env_config

DEFAULT_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_EPISODE_LENGTH = 32
POLICY_NAMES = ("random", "greedy_coverage", "frontier_search")


def run_reproducibility_validation(
    *,
    episode_length: int = DEFAULT_EPISODE_LENGTH,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> dict[str, Any]:
    """Run deterministic rollout comparisons and return a summary."""
    if episode_length <= 0:
        raise ValueError("episode_length must be positive")
    if len(seeds) < 2:
        raise ValueError("at least two seeds are required")

    failures: list[dict[str, Any]] = []
    same_seed_checks: dict[str, str] = {}

    for policy_name in POLICY_NAMES:
        first = _rollout_trace(policy_name, seed=int(seeds[0]), episode_length=episode_length)
        second = _rollout_trace(policy_name, seed=int(seeds[0]), episode_length=episode_length)
        if _traces_equal(first, second):
            same_seed_checks[policy_name] = "pass"
        else:
            same_seed_checks[policy_name] = "fail"
            failures.append(
                {
                    "check": "same_seed_same_policy",
                    "policy": policy_name,
                    "seed": int(seeds[0]),
                    "reason": "rollout traces differed for identical seed and policy",
                }
            )

    different_first = _rollout_trace("random", seed=int(seeds[0]), episode_length=episode_length)
    different_second = _rollout_trace("random", seed=int(seeds[1]), episode_length=episode_length)
    different_seed_check = "pass" if not _traces_equal(different_first, different_second) else "fail"
    if different_seed_check == "fail":
        failures.append(
            {
                "check": "different_seeds_different_trace",
                "policy": "random",
                "seeds": [int(seeds[0]), int(seeds[1])],
                "reason": "different seeds produced identical maps and metric sequences",
            }
        )

    torch_seeded = _torch_seed_check(int(seeds[0]))
    if not torch_seeded:
        failures.append(
            {
                "check": "torch_seed",
                "reason": "torch manual seeding did not reproduce random tensor values",
            }
        )

    return {
        "status": "pass" if not failures else "fail",
        "episode_length": int(episode_length),
        "seeds": [int(seed) for seed in seeds],
        "same_seed_checks": same_seed_checks,
        "different_seed_check": different_seed_check,
        "torch_seeded": bool(torch_seeded),
        "failures": failures,
    }


def set_global_seeds(seed: int) -> None:
    """Seed Python, NumPy, PyTorch, and CUDA if available."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rollout_trace(policy_name: str, *, seed: int, episode_length: int) -> dict[str, Any]:
    """Return a comparable trace for one policy and seed."""
    set_global_seeds(seed)
    env = CoverageSearchEnv(
        build_env_config(
            height=20,
            width=20,
            num_agents=3,
            num_targets=3,
            episode_length=episode_length,
        )
    )
    observations, state, _ = env.reset(seed=seed)
    policy = _make_policy(policy_name, seed=seed)
    trace: dict[str, Any] = {
        "obstacle_map": state["obstacle_map"].astype(np.int8).tolist(),
        "no_fly_map": state["no_fly_map"].astype(np.int8).tolist(),
        "priority_map": state["priority_map"].astype(np.float64).tolist(),
        "uav_start_positions": state["uav_positions"].astype(np.int64).tolist(),
        "target_positions": state["target_positions"].astype(np.int64).tolist(),
        "coverage_ratio": [],
        "weighted_aoi": [],
        "detected_targets": [],
        "reward": [],
        "connectivity_ratio": [],
    }
    _append_metrics(trace, env.get_metrics(), reward=0.0)

    terminated = False
    truncated = False
    while not terminated and not truncated:
        available_actions = [
            env.get_avail_actions(agent_id) for agent_id in range(env.num_agents)
        ]
        actions = policy.act_batch(observations, available_actions)
        observations, _, reward, terminated, truncated, _ = env.step(actions)
        _append_metrics(trace, env.get_metrics(), reward=float(reward))
    return trace


def _make_policy(policy_name: str, *, seed: int) -> Any:
    if policy_name == "random":
        return RandomPolicy(seed=seed)
    if policy_name == "greedy_coverage":
        return GreedyCoveragePolicy()
    if policy_name == "frontier_search":
        return FrontierSearchPolicy()
    raise ValueError(f"unsupported policy: {policy_name}")


def _append_metrics(
    trace: dict[str, Any],
    metrics: dict[str, float | int],
    *,
    reward: float,
) -> None:
    trace["coverage_ratio"].append(float(metrics["coverage_ratio"]))
    trace["weighted_aoi"].append(float(metrics["weighted_aoi"]))
    trace["detected_targets"].append(int(metrics["detected_targets"]))
    trace["reward"].append(float(reward))
    trace["connectivity_ratio"].append(float(metrics["connectivity_ratio"]))


def _traces_equal(first: dict[str, Any], second: dict[str, Any]) -> bool:
    return first == second


def _torch_seed_check(seed: int) -> bool:
    set_global_seeds(seed)
    first = torch.rand(8)
    set_global_seeds(seed)
    second = torch.rand(8)
    return bool(torch.equal(first, second))


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-length", type=int, default=DEFAULT_EPISODE_LENGTH)
    parser.add_argument("--seeds", default="0,1,2,3,4")
    args = parser.parse_args(argv)

    summary = run_reproducibility_validation(
        episode_length=args.episode_length,
        seeds=_parse_csv_ints(args.seeds),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    if summary["status"] != "pass":
        raise SystemExit(1)


def _parse_csv_ints(value: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in value.split(",") if part.strip())


if __name__ == "__main__":
    main()
