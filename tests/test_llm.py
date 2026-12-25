from adaptive_hitl_agent.core import rule_based_language_model
from adaptive_hitl_agent.core import bm25_retriever


def test_rule_based_model_handles_direct_tool_and_retrieval_context() -> None:
    model = rule_based_language_model()

    direct = model.answer("what is the capital of france?")
    assert direct.text == "paris"
    assert direct.confidence == 0.96

    tool = model.answer("calculate 2 + 2", tool_output="4")
    assert tool.text == "4"
    assert tool.confidence == 0.99

    documents = bm25_retriever.from_package_data().retrieve(
        "what is the orion latency target?",
        top_k=1,
    )
    retrieved = model.answer("what is the orion latency target?", documents)
    assert retrieved.text == "120 milliseconds"
    assert retrieved.confidence > 0.72


def test_tool_failure_does_not_override_valid_model_evidence() -> None:
    model = rule_based_language_model()
    assert model.answer("what is the capital of france?", tool_output="tool_error").text == "paris"
    documents = bm25_retriever.from_package_data().retrieve("what is the orion latency target?")
    answer = model.answer("what is the orion latency target?", documents, "tool_error")
    assert answer.text == "120 milliseconds"
