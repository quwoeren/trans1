import csv
import json

import torch

from algorithms.mappo.actor import MAPPOActor
from envs.coverage_search_env import CoverageSearchEnv
from scripts.evaluate import EVAL_METRIC_COLUMNS, build_eval_env_config, run_evaluation


def test_unified_evaluation_random_saves_episode_csv_and_summary_json(tmp_path):
    result = run_evaluation(
        method="random",
        config_path=None,
        checkpoint_path=None,
        num_seeds=2,
        num_episodes=1,
        output_dir=tmp_path,
        packet_loss=0.0,
        comm_radius=5.0,
        num_agents=2,
        map_type="open",
        safety_shield_enabled=True,
    )

    episode_csv = tmp_path / "random_episodes.csv"
    summary_json = tmp_path / "random_summary.json"
    assert result["episode_csv"] == episode_csv
    assert result["summary_json"] == summary_json
    assert episode_csv.exists()
    assert summary_json.exists()

    with episode_csv.open(newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 2
    for column in EVAL_METRIC_COLUMNS:
        assert column in rows[0]

    summary = json.loads(summary_json.read_text())
    assert summary["method"] == "random"
    assert summary["num_seeds"] == 2
    assert summary["num_episodes"] == 1
    assert "mean_episode_return" in summary


def test_unified_evaluation_greedy_coverage_runs(tmp_path):
    result = run_evaluation(
        method="greedy_coverage",
        config_path=None,
        checkpoint_path=None,
        num_seeds=1,
        num_episodes=2,
        output_dir=tmp_path,
        packet_loss=0.0,
        comm_radius=5.0,
        num_agents=2,
        map_type="open",
        safety_shield_enabled=True,
    )

    with result["episode_csv"].open(newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 2
    assert all(row["method"] == "greedy_coverage" for row in rows)


def test_unified_evaluation_loads_mappo_checkpoint(tmp_path):
    env_config = build_eval_env_config(
        config_path=None,
        packet_loss=0.0,
        comm_radius=5.0,
        num_agents=2,
        map_type="open",
        safety_shield_enabled=True,
    )
    env = CoverageSearchEnv(env_config)
    obs, _, _ = env.reset(seed=0)
    actor = MAPPOActor.from_observation(obs[0], hidden_dim=64)
    checkpoint_path = tmp_path / "mappo_actor.pt"
    torch.save({"actor_state_dict": actor.state_dict()}, checkpoint_path)

    result = run_evaluation(
        method="mappo",
        config_path=None,
        checkpoint_path=checkpoint_path,
        num_seeds=1,
        num_episodes=1,
        output_dir=tmp_path,
        packet_loss=0.0,
        comm_radius=5.0,
        num_agents=2,
        map_type="open",
        safety_shield_enabled=True,
    )

    with result["summary_json"].open() as json_file:
        summary = json.load(json_file)
    assert summary["method"] == "mappo"
    assert summary["checkpoint"] == str(checkpoint_path)
