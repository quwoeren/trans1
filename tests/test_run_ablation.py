import csv
import json

from scripts.run_ablation import REQUIRED_PAPER_VARIANTS, run_ablation


def test_required_paper_ablation_variants_are_declared():
    assert REQUIRED_PAPER_VARIANTS == (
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


def test_run_ablation_writes_variant_outputs_and_summary(tmp_path):
    result = run_ablation(
        config_path=None,
        output_dir=tmp_path,
        variants=(
            "mappo",
            "hgs_marl_without_graph_communication",
            "hgs_marl_without_safety_shield",
        ),
        num_seeds=1,
        num_episodes=1,
        packet_loss=0.0,
        comm_radius=5.0,
        num_agents=2,
        map_type="open",
        mappo_checkpoint=None,
        hgs_checkpoint=None,
    )

    assert result["summary_csv"] == tmp_path / "summary.csv"
    assert result["summary_csv"].exists()
    with result["summary_csv"].open(newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert [row["variant"] for row in rows] == [
        "mappo",
        "hgs_marl_without_graph_communication",
        "hgs_marl_without_safety_shield",
    ]
    assert "mean_episode_return" in rows[0]

    graph_overrides = json.loads(
        (tmp_path / "hgs_marl_without_graph_communication" / "overrides.json").read_text()
    )
    assert graph_overrides["graph_mode"] == "self_only"
    assert graph_overrides["disable_age_map"] is False
    assert graph_overrides["disable_belief_map"] is False

    no_safety_overrides = json.loads(
        (tmp_path / "hgs_marl_without_safety_shield" / "overrides.json").read_text()
    )
    assert no_safety_overrides["safety_shield_enabled"] is False
    assert (tmp_path / "hgs_marl_without_safety_shield" / "episodes.csv").exists()
    assert (tmp_path / "hgs_marl_without_safety_shield" / "summary.json").exists()


def test_run_ablation_can_evaluate_non_learning_baselines(tmp_path):
    run_ablation(
        config_path=None,
        output_dir=tmp_path,
        variants=("random", "greedy_coverage"),
        num_seeds=1,
        num_episodes=1,
        packet_loss=0.0,
        comm_radius=5.0,
        num_agents=2,
        map_type="open",
        mappo_checkpoint=None,
        hgs_checkpoint=None,
    )

    assert (tmp_path / "random" / "episodes.csv").exists()
    assert (tmp_path / "random" / "summary.json").exists()
    assert (tmp_path / "greedy_coverage" / "episodes.csv").exists()
    with (tmp_path / "summary.csv").open(newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert {row["variant"] for row in rows} == {"random", "greedy_coverage"}
