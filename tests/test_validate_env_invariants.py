from scripts.validate_env_invariants import REQUIRED_METRIC_KEYS, run_invariant_validation


def test_invariant_validator_runs_small_rollout_and_reports_summary():
    summary = run_invariant_validation(
        map_sizes=((20, 20),),
        num_agents_values=(2,),
        num_targets_values=(3,),
        episode_length=3,
        seeds=(0,),
    )

    assert summary["status"] == "pass"
    assert summary["total_rollouts"] == 1
    assert 1 <= summary["total_steps"] <= 3
    assert summary["failures"] == []
    assert set(REQUIRED_METRIC_KEYS).issubset(summary["required_metric_keys"])
    assert "isolated_agents" in summary["required_metric_keys"]
    assert "belief_entropy_finite_non_negative" in summary["checked_invariants"]
    assert summary["settings"][0]["map_size"] == "20x20"
    assert summary["settings"][0]["num_agents"] == 2
    assert summary["settings"][0]["num_targets"] == 3
