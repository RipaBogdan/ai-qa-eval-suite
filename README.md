# AI QA Evaluation Suite (`ai-qa-eval-suite`)

An automated quality assurance and evaluation framework for LLM-powered applications, built with **Python**, **PyTest**, **DeepEval**, and multi-provider support (**Google Gemini** & **Anthropic Claude**).

Designed with SDET best practices, the suite separates fast, deterministic contract checks from quota-intensive LLM-as-a-judge evaluations to prevent false positives, control API costs, and maintain reliable CI/CD execution.

---

## Key Engineering Highlights

* **Dual-Tier Evaluation Architecture:**
  * **Tier 1 — Fast & Deterministic (`not llm_eval`):** Validates grounding contracts, out-of-context refusal rules, negative context shifts, error handling, and mock behavior with zero/minimal API quota usage.
  * **Tier 2 — LLM-as-a-Judge (`@pytest.mark.llm_eval`):** Evaluates response **Faithfulness** and **Answer Relevancy** using `DeepEval` metrics backed by a custom judge wrapper (`GeminiJudgeModel`).
* **Custom Judge & Free-Tier Resilience:** Implements a custom `DeepEvalBaseLLM` wrapper (`src/gemini_judge.py`) configured for `v1beta`, sequential metric execution, dynamic `retryDelay` parsing, and rate-limit backoff (`429` / `503`).
* **Anti-False-Positive & Negative Testing:** Includes negative test cases (changed context windows, in-context claims that must not be falsely refused, and judge calibration tests verifying fabricated claims fail `FaithfulnessMetric`).
* **Multi-Provider Abstraction:** Supports `gemini`, `claude`, and a local `mock` mode via environment configuration.

---

## Project Structure

```text
ai-qa-eval-suite/
├── src/
│   ├── assistant.py          # Multi-provider LLM client (Gemini, Claude, Mock) with retry handling
│   └── gemini_judge.py       # Custom DeepEvalBaseLLM judge implementation for Gemini
├── tests/
│   ├── conftest.py           # Provider fixtures, judge initialization, and rate-limit pacing
│   └── test_llm_quality.py   # Tier 1 deterministic/negative tests & Tier 2 DeepEval judge tests
├── .vscode/
│   └── settings.json         # Excludes @pytest.mark.llm_eval from default Test Explorer runs
├── .env.example              # Environment variable template
├── pyproject.toml            # PyTest configuration and custom markers
└── README.md

---

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/RipaBogdan/ai-qa-eval-suite.git](https://github.com/RipaBogdan/ai-qa-eval-suite.git)
   cd ai-qa-eval-suite

2. **Create & activate virtual env**
    PowerShell
        python -m venv .venv
        .\.venv\Scripts\Activate.ps1
    Bash
        python3 -m venv .venv
        source .venv/bin/activate

3. Install dependencies: 
    Bash
        pip install -r requirements.txt

4. Configure env variables: 
    edit .env: 
     GEMINI_API_KEY=your_gemini_api_key_here
     ANTHROPIC_API_KEY=your_anthropic_api_key_here

---

## Running Tests
1. Tier 1 — Fast / Deterministic Suite (Default)
   Bash
        pytest -m "not llm_eval" -v
2. Tier 1 — Live Provider Grounding & Negative Checks
    Bash
        TEST_PROVIDER=gemini pytest -m "not llm_eval" -v   
3. Tier 2 — Live LLM-as-a-Judge Evaluation (DeepEval) 
    Runs FaithfulnessMetric, AnswerRelevancyMetric, and judge calibration tests on demand:
    Bash
        EVAL_PROVIDER=gemini EVAL_JUDGE_MODEL=gemini-2.5-flash-lite pytest -m "llm_eval" -v