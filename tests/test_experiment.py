import dataclasses
import json

import pytest

from dynpricing.config import ExperimentConfig
from dynpricing.evaluation import plots
from dynpricing.training import experiment

pytest.importorskip("stable_baselines3")


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """One small experiment, shared by the assertions below."""
    exp = ExperimentConfig(
        name="integration",
        env="seasonal",
        agents=("myopic", "dp", "bandit_quick"),
        base_seed=11,
        n_runs=2,
        checkpoints=2,
        n_rollout_episodes=20,
    )
    root = tmp_path_factory.mktemp("results")
    return experiment.run(exp, root=root), root / exp.name


def test_results_are_written_and_reloadable(finished):
    doc, out_dir = finished
    assert (out_dir / "results.json").exists()
    assert json.loads((out_dir / "results.json").read_text())["agents"].keys() == doc[
        "agents"
    ].keys()


def test_dp_attains_the_optimum_and_others_do_not(finished):
    doc, _ = finished
    optimal = doc["optimal_value"]
    assert doc["agents"]["dp"]["curve"][-1]["value_mean"] == pytest.approx(optimal)
    for name in ("myopic", "bandit_quick"):
        assert doc["agents"][name]["curve"][-1]["value_mean"] < optimal


def test_learner_records_one_value_per_run_and_checkpoint(finished):
    doc, _ = finished
    record = doc["agents"]["bandit_quick"]
    assert record["kind"] == "learner"
    assert len(record["curve"]) == 2
    assert all(len(point["values"]) == 2 for point in record["curve"])
    assert record["curve"][1]["steps"] > record["curve"][0]["steps"]


def test_oracles_are_recorded_without_seed_variation(finished):
    doc, _ = finished
    record = doc["agents"]["myopic"]
    assert record["kind"] == "oracle"
    assert len(record["final_values"]) == 1


def test_behaviour_summary_is_populated(finished):
    doc, _ = finished
    behaviour = doc["agents"]["myopic"]["behaviour"]
    assert behaviour["units_sold_mean"] > 0
    assert 0.0 <= behaviour["stockout_rate"] <= 1.0
    assert len(behaviour["mean_price_path"]) == doc["env"]["horizon"]


def test_figures_are_generated(finished):
    _, out_dir = finished
    written = plots.generate_all(out_dir)
    assert len(written) == 4
    for path in written:
        assert path.exists() and path.stat().st_size > 5_000


def test_unconstrained_environment_is_refused():
    exp = ExperimentConfig(
        name="bad", env="unconstrained", agents=("myopic",), n_runs=2, n_rollout_episodes=5
    )
    with pytest.raises(ValueError, match="finite-inventory"):
        experiment.run(exp)


def test_experiment_config_validates_run_count():
    with pytest.raises(ValueError, match="at least 2 runs"):
        dataclasses.replace(
            ExperimentConfig(name="x", env="seasonal", agents=("dp",)), n_runs=1
        )
