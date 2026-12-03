import os
import time
import pytest
from src.gemini_judge import GeminiJudgeModel


@pytest.fixture
def target_provider() -> str:
    """Selects provider via TEST_PROVIDER env var; defaults to mock to protect API quota."""
    explicit = os.getenv("TEST_PROVIDER")
    if explicit:
        return explicit.lower()
    return "mock"


@pytest.fixture
def live_provider() -> str:
    """Provider used specifically for live LLM evaluation tests."""
    explicit = os.getenv("EVAL_PROVIDER")
    if explicit:
        return explicit.lower()
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "claude"
    return "mock"


@pytest.fixture
def judge_model() -> GeminiJudgeModel:
    """Instantiates the Gemini judge using a lightweight default model unless overridden."""
    model_name = os.getenv("EVAL_JUDGE_MODEL", "gemini-2.5-flash-lite")
    return GeminiJudgeModel(model_name=model_name)


@pytest.fixture(autouse=True)
def pace_live_eval_tests(request: pytest.FixtureRequest, live_provider: str):
    """Pauses after @pytest.mark.llm_eval tests on free-tier providers."""
    yield
    if request.node.get_closest_marker("llm_eval") and live_provider in {"gemini", "claude"}:
        time.sleep(12.0)