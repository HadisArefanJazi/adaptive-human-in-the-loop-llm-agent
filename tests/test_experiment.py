import json
import pytest
from pathlib import Path as path_type

from adaptive_hitl_agent.evaluate import (
    agent_components,
    experiment_config,
    load_tasks,
    make_environment_factory,
    run_experiment,
)
from adaptive_hitl_agent.core import oracle_human_reviewer
from adaptive_hitl_agent.core import rule_based_language_model
from adaptive_hitl_agent.dqn import training_config, train_dqn
from adaptive_hitl_agent.core import bm25_retriever
from adaptive_hitl_agent.core import safe_calculator


def components() -> agent_components:
    return agent_components(
        retriever=bm25_retriever.from_package_data(),
        language_model=rule_based_language_model(),
        calculator=safe_calculator(),
        human_reviewer=oracle_human_reviewer(),
    )


def test_dataset_has_all_routes_in_both_splits() -> None:
    tasks = load_tasks()
    for split in ("train", "test"):
        categories = {task.category for task in tasks if task.split == split}
        assert categories == {"direct", "retrieve", "tool", "human"}


def test_short_dqn_training_returns_a_valid_policy() -> None:
    tasks = [task for task in load_tasks() if task.split == "train"]
    factory = make_environment_factory(
        components(),
        experiment_config(training_episodes=40),
    )
    result = train_dqn(tasks, factory, training_config(episodes=40, seed=3))
    environment = factory(tasks[0])
    action = result.select_action(
        environment.observe(),
        environment.available_actions(),
    )

    assert action in environment.available_actions()


def test_experiment_evaluates_all_comparison_policies() -> None:
    result = run_experiment(experiment_config(training_episodes=50, seed=11))
    assert {
        "adaptive_rl",
        "confidence_rag",
        "always_retrieve",
        "heuristic_router",
        "no_human",
        "direct_only",
    } == set(result)
    assert all(0 <= metrics.system_success <= 1 for metrics in result.values())


def test_seed7_benchmark_is_reproducible() -> None:
    result = run_experiment(experiment_config(training_episodes=3000, seed=7))
    reference = path_type(__file__).resolve().parents[1] / "results/benchmark_seed7.json"
    expected = json.loads(reference.read_text(encoding="utf-8"))["metrics"]
    actual = {name: scores.as_dict() for name, scores in result.items()}
    assert set(actual) == set(expected)
    for name, scores in actual.items():
        expected_scores = expected[name]
        assert scores.keys() == expected_scores.keys()
        for metric, value in scores.items():
            assert value == pytest.approx(expected_scores[metric], abs=1e-12, rel=1e-12)


def test_bundled_dataset_has_requested_sizes_and_is_held_out() -> None:
    tasks = load_tasks()
    assert len({task.task_id for task in tasks}) == len(tasks)
    assert len({task.question.casefold().strip() for task in tasks}) == len(tasks)
    expected_counts = {
        "train": {"direct": 5, "retrieve": 155, "tool": 185, "human": 155},
        "test": {"direct": 3, "retrieve": 67, "tool": 67, "human": 63},
    }
    for split, expected in expected_counts.items():
        counts: dict[str, int] = {}
        for task in tasks:
            if task.split == split:
                counts[task.category] = counts.get(task.category, 0) + 1
        assert counts == expected
    assert sum(expected_counts["train"].values()) == 500
    assert sum(expected_counts["test"].values()) == 200


def test_experiment_writes_only_aggregate_metrics(tmp_path):
    result = run_experiment(experiment_config(training_episodes=1), tmp_path)
    assert {path.name for path in tmp_path.iterdir()} == {"metrics.json"}
    payload = json.loads((tmp_path / "metrics.json").read_text())
    assert payload["config"]["seed"] == 7
    assert payload["training"]["episodes"] == 1
    assert payload["metrics"] == {name: scores.as_dict() for name, scores in result.items()}
