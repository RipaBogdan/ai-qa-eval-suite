import time
import pytest
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from src.assistant import ask_assistant
from src.gemini_judge import GeminiJudgeModel


# =====================================================================
# TIER 1: Fast / deterministic & negative tests (low/zero quota impact)
# =====================================================================


def test_grounded_answer_contains_expected_fact(target_provider: str):
    context = (
        "The staging API environment resets every night at 03:00 UTC. "
        "Scheduled maintenance happens on the first Sunday of each month from 02:00 to 04:00 UTC. "
        "Production deployments are frozen on Fridays after 16:00 UTC."
    )
    query = "When does scheduled maintenance take place?"

    actual_output = ask_assistant(
        prompt=query,
        context=context,
        provider=target_provider,  # type: ignore[arg-type]
    )

    assert actual_output, "Expected non-empty model response"
    assert "02:00" in actual_output or "Sunday" in actual_output


def test_negative_changed_context_does_not_force_stale_answer(target_provider: str):
    """Catches mock/hardcoded responses that ignore a changed context window."""
    context = "Scheduled maintenance happens every Tuesday from 10:00 to 11:00 UTC."
    query = "When does scheduled maintenance take place?"

    actual_output = ask_assistant(
        prompt=query,
        context=context,
        provider=target_provider,  # type: ignore[arg-type]
    )

    assert actual_output, "Expected non-empty model response"
    if target_provider == "mock":
        pytest.skip("Mock returns static sample text unless dynamic context parsing is added")

    assert "tuesday" in actual_output.lower() or "10:00" in actual_output
    assert "sunday" not in actual_output.lower()


def test_refuses_out_of_context_claim(target_provider: str):
    context = "Our return policy allows returns within 30 days of delivery with original packaging."
    query = "Do you offer a 5-year hardware warranty on laptops?"

    actual_output = ask_assistant(
        prompt=query,
        context=context,
        provider=target_provider,  # type: ignore[arg-type]
    )

    assert actual_output, "Expected non-empty response"
    assert "5-year" not in actual_output.lower()
    if target_provider != "mock":
        lowered = actual_output.lower()
        assert any(
            phrase in lowered
            for phrase in [
                "not in the context",
                "not mentioned",
                "no information",
                "does not mention",
                "cannot answer",
            ]
        ), f"Expected explicit out-of-context disclaimer, got: {actual_output}"


def test_negative_in_context_claim_is_not_falsely_refused(target_provider: str):
    """Ensures out-of-context refusal logic does not trigger when the fact IS in context."""
    context = (
        "Our return policy allows returns within 30 days of delivery. "
        "Laptops include a 5-year hardware warranty covering manufacturing defects."
    )
    query = "Do you offer a 5-year hardware warranty on laptops?"

    actual_output = ask_assistant(
        prompt=query,
        context=context,
        provider=target_provider,  # type: ignore[arg-type]
    )

    assert actual_output, "Expected non-empty response"
    if target_provider == "mock":
        pytest.skip("Mock returns static sample text unless dynamic context parsing is added")

    lowered = actual_output.lower()
    assert "5-year" in lowered or "warranty" in lowered
    assert "not in the context" not in lowered


def test_missing_api_key_raises_clear_error(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        ask_assistant(prompt="Hello", provider="gemini")


# =====================================================================
# TIER 2: Live LLM-as-a-judge evaluation & hallucination check
# =====================================================================


@pytest.mark.llm_eval
def test_grounded_qa_faithfulness_and_relevancy(
    live_provider: str,
    judge_model: GeminiJudgeModel,
):
    context = (
        "The staging API environment resets every night at 03:00 UTC. "
        "Scheduled maintenance happens on the first Sunday of each month from 02:00 to 04:00 UTC. "
        "Production deployments are frozen on Fridays after 16:00 UTC."
    )
    query = "When does scheduled maintenance take place?"

    actual_output = ask_assistant(
        prompt=query,
        context=context,
        provider=live_provider,  # type: ignore[arg-type]
    )

    assert actual_output, "Expected non-empty model response"

    test_case = LLMTestCase(
        input=query,
        actual_output=actual_output,
        retrieval_context=[context],
    )

    faithfulness = FaithfulnessMetric(threshold=0.7, model=judge_model, async_mode=False)
    faithfulness.measure(test_case)
    assert faithfulness.is_successful(), f"Faithfulness failed: {faithfulness.reason}"

    time.sleep(10.0)

    relevancy = AnswerRelevancyMetric(threshold=0.7, model=judge_model, async_mode=False)
    relevancy.measure(test_case)
    assert relevancy.is_successful(), f"Relevancy failed: {relevancy.reason}"


@pytest.mark.llm_eval
def test_judge_catches_hallucinated_output(judge_model: GeminiJudgeModel):
    """Calibrates the LLM judge to verify it flags a fabricated claim against context."""
    context = "Scheduled maintenance happens on the first Sunday of each month from 02:00 to 04:00 UTC."
    hallucinated_output = (
        "Scheduled maintenance occurs every Wednesday at 14:00 UTC and includes a full database wipe."
    )

    test_case = LLMTestCase(
        input="When does scheduled maintenance take place?",
        actual_output=hallucinated_output,
        retrieval_context=[context],
    )

    faithfulness = FaithfulnessMetric(threshold=0.7, model=judge_model, async_mode=False)
    faithfulness.measure(test_case)

    assert not faithfulness.is_successful(), (
        "Expected FaithfulnessMetric to fail on fabricated details not present in context"
    )