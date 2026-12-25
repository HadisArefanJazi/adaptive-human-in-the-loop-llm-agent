import pytest

from adaptive_hitl_agent.core import (
    action_type, model_answer, resource_usage, reward_config_type, step_result,
    task_record, document_record, retrieved_document,
)
from adaptive_hitl_agent.dqn import training_config, transition_record
from adaptive_hitl_agent.evaluate import (
    confidence_gated_rag_policy, experiment_config, no_human_policy, policy_metrics,
)


def test_records_store_constructor_values():
    task = task_record("id", "question", ("answer",), "test", "direct")
    assert task.task_id == "id" and task.reference_answer == "answer"
    model = model_answer("answer", 0.8)
    assert model.text == "answer" and model.confidence == 0.8
    document = document_record("id", "title", "text", "answer")
    retrieved = retrieved_document(document, 0.5)
    assert retrieved.document is document and retrieved.score == 0.5
    transition = transition_record((1.0,), 0, 0.5, (0.0,), (False,), True)
    assert transition.state == (1.0,) and transition.action == 0
    assert transition.reward == 0.5 and transition.done
    assert transition.next_state == (0.0,) and transition.next_mask == (False,)
    assert confidence_gated_rag_policy().confidence_threshold == 0.5
    assert no_human_policy("policy").learned_policy == "policy"


def test_resource_copy_is_independent():
    usage = resource_usage()
    usage.tokens = 3
    copied = usage.copy()
    assert copied.as_dict() == usage.as_dict()
    copied.tokens = 9
    assert usage.tokens == 3
    assert copied.delta(usage).tokens == 6


def test_step_result_contains_the_outcome():
    result = step_result(None, 0.5, True, "answer", True, action_type.answer_directly)
    assert result.reward == 0.5 and result.done and result.correct
    assert result.answer == "answer" and result.observation is None


def test_configuration_exports_are_detached_and_include_nested_reward_values():
    config = experiment_config(reward=reward_config_type(tool_cost=0.1))
    payload = config.as_dict()
    assert payload == {
        "training_episodes": 3000, "seed": 7, "max_steps": 3, "retrieval_top_k": 2,
        "reward": {
            "success_reward": 1.0, "failure_penalty": -0.25, "token_cost": 0.002,
            "retrieval_cost": 0.08, "tool_cost": 0.1, "human_cost": 0.45,
            "latency_cost": 0.02,
        },
    }
    payload["reward"]["tool_cost"] = 9
    assert config.reward.tool_cost == 0.1
    first, second = experiment_config(), experiment_config()
    first.reward.tool_cost = 9
    assert second.reward.tool_cost == 0.04
    assert training_config(seed=3).as_dict()["seed"] == 3


def test_metric_exports_copy_category_counts():
    metrics = policy_metrics(*(0.0,) * 11, success_by_category={"direct": 1.0})
    exported = metrics.as_dict()
    exported["success_by_category"]["direct"] = 0.0
    assert metrics.success_by_category == {"direct": 1.0}
    assert set(exported) == set(metrics._fields)


@pytest.mark.parametrize("name", [
    "success_reward", "failure_penalty", "token_cost", "retrieval_cost",
    "tool_cost", "human_cost", "latency_cost",
])
def test_reward_fields_reject_nonfinite_values(name):
    with pytest.raises(ValueError, match="finite"):
        reward_config_type(**{name: float("nan")})
