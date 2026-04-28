import csv

from scripts.plot_results import (
    collect_result_rows,
    generate_figures,
    normalize_row,
)


def test_normalize_row_maps_baseline_schema_to_common_metrics():
    row = normalize_row(
        {
            "baseline": "random",
            "seed": "0",
            "total_reward": "-12.5",
            "coverage_ratio": "0.4",
            "weighted_aoi": "10.0",
        },
        source_name="random",
    )

    assert row["method"] == "random"
    assert row["episode_return"] == -12.5
    assert row["coverage_ratio"] == 0.4
    assert row["weighted_aoi"] == 10.0


def test_generate_comparison_figure_from_baseline_results(tmp_path):
    input_csv = tmp_path / "baseline.csv"
    with input_csv.open("w", newline="") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "baseline",
                "seed",
                "total_reward",
                "coverage_ratio",
                "weighted_aoi",
                "detected_targets",
                "collision_count",
                "connectivity_ratio",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "baseline": "random",
                "seed": 0,
                "total_reward": -5.0,
                "coverage_ratio": 0.2,
                "weighted_aoi": 10.0,
                "detected_targets": 1,
                "collision_count": 0,
                "connectivity_ratio": 0.5,
            }
        )
        writer.writerow(
            {
                "baseline": "random",
                "seed": 1,
                "total_reward": -3.0,
                "coverage_ratio": 0.4,
                "weighted_aoi": 8.0,
                "detected_targets": 2,
                "collision_count": 0,
                "connectivity_ratio": 1.0,
            }
        )

    rows = collect_result_rows([input_csv])
    outputs = generate_figures(
        rows,
        output_dir=tmp_path / "figures",
        figure_set="comparison",
    )

    assert outputs
    assert tmp_path / "figures" / "comparison_coverage_ratio.png" in outputs
    assert (tmp_path / "figures" / "comparison_coverage_ratio.pdf").exists()


def test_generate_robustness_and_generalization_figures(tmp_path):
    rows = [
        {
            "method": "random",
            "seed": 0,
            "packet_loss": loss,
            "comm_radius_label": radius,
            "comm_radius": comm_radius,
            "num_agents": agents,
            "map_seed": seed,
            "coverage_ratio": coverage,
            "episode_return": -1.0,
        }
        for loss, radius, comm_radius, agents, seed, coverage in (
            (0.0, "short", 3.0, 2, 1000, 0.2),
            (0.5, "short", 3.0, 2, 1001, 0.1),
            (0.0, "long", 10.0, 4, 1000, 0.3),
            (0.5, "long", 10.0, 4, 1001, 0.15),
        )
    ]

    outputs = generate_figures(
        rows,
        output_dir=tmp_path / "figures",
        figure_set="all",
    )

    assert tmp_path / "figures" / "robustness_packet_loss_coverage_ratio.png" in outputs
    assert tmp_path / "figures" / "robustness_comm_radius_coverage_ratio.pdf" in outputs
    assert tmp_path / "figures" / "generalization_num_agents_coverage_ratio.png" in outputs
    assert tmp_path / "figures" / "generalization_unseen_maps_coverage_ratio.pdf" in outputs
