from scripts.validate_reproducibility import run_reproducibility_validation


def test_reproducibility_validator_reports_deterministic_rollouts():
    summary = run_reproducibility_validation(episode_length=5, seeds=(0, 1))

    assert summary["status"] == "pass"
    assert summary["same_seed_checks"]["random"] == "pass"
    assert summary["same_seed_checks"]["greedy_coverage"] == "pass"
    assert summary["same_seed_checks"]["frontier_search"] == "pass"
    assert summary["different_seed_check"] == "pass"
    assert summary["torch_seeded"] in {True, False}
    assert summary["failures"] == []
