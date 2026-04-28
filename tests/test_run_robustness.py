import csv
import json

from scripts.run_robustness import (
    COMM_RADIUS_VALUES,
    PACKET_LOSS_VALUES,
    build_robustness_settings,
    run_robustness,
)


def test_quick_mode_uses_manageable_subset_of_robustness_grid():
    settings = build_robustness_settings(quick=True)

    assert len(settings) < len(PACKET_LOSS_VALUES) * len(COMM_RADIUS_VALUES) * 3 * 3 * 3
    assert settings[0].packet_loss in PACKET_LOSS_VALUES
    assert settings[0].comm_radius_label in COMM_RADIUS_VALUES
    assert settings[0].map_seed >= 1000


def test_run_robustness_quick_writes_structured_outputs(tmp_path):
    result = run_robustness(
        methods=("random",),
        config_path=None,
        output_dir=tmp_path,
        quick=True,
        num_seeds=1,
        num_episodes=1,
        num_agents=2,
        map_type="open",
        mappo_checkpoint=None,
        hgs_checkpoint=None,
    )

    assert result["summary_csv"] == tmp_path / "robustness_summary.csv"
    assert result["summary_csv"].exists()
    with result["summary_csv"].open(newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert rows
    assert rows[0]["method"] == "random"
    for key in (
        "packet_loss",
        "comm_radius_label",
        "obstacle_density",
        "target_density",
        "agent_dropout_count",
        "map_seed",
        "mean_episode_return",
    ):
        assert key in rows[0]

    first_setting_dir = result["settings"][0]["setting_dir"]
    assert (first_setting_dir / "episodes.csv").exists()
    assert (first_setting_dir / "summary.json").exists()
    assert (first_setting_dir / "setting.json").exists()
    setting = json.loads((first_setting_dir / "setting.json").read_text())
    assert setting["method"] == "random"
    assert "effective_num_agents" in setting


def test_run_robustness_supports_multiple_non_learning_methods(tmp_path):
    run_robustness(
        methods=("random", "greedy_coverage"),
        config_path=None,
        output_dir=tmp_path,
        quick=True,
        num_seeds=1,
        num_episodes=1,
        num_agents=2,
        map_type="open",
        mappo_checkpoint=None,
        hgs_checkpoint=None,
    )

    assert (tmp_path / "random").exists()
    assert (tmp_path / "greedy_coverage").exists()
    with (tmp_path / "robustness_summary.csv").open(newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert {row["method"] for row in rows} == {"random", "greedy_coverage"}
