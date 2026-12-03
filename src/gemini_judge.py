import os
import re
import time
from dotenv import load_dotenv
from deepeval.models.base_model import DeepEvalBaseLLM
from google import genai
from google.genai import types
from google.genai.errors import APIError

load_dotenv(override=True)


class GeminiJudgeModel(DeepEvalBaseLLM):
    def __init__(self, model_name: str = "gemini-2.5-flash"):
        self.model_name = model_name
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Missing GEMINI_API_KEY in environment or .env")
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(api_version="v1beta"),
        )
        super().__init__(model=model_name)

    def load_model(self):
        return self._client

    def get_model_name(self) -> str:
        return f"Gemini ({self.model_name})"

    def _call_gemini(self, prompt: str) -> str:
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.0),
                )
                return (response.text or "").strip()
            except APIError as exc:
                if exc.code in (429, 503) and attempt < max_attempts:
                    match = re.search(r"retry in ([0-9.]+)s", str(exc))
                    wait_seconds = (
                        float(match.group(1)) + 1.5
                        if match
                        else (35.0 if exc.code == 429 else 3.0 * attempt)
                    )
                    time.sleep(min(wait_seconds, 65.0))
                    continue
                raise

    def generate(self, prompt: str) -> str:
        return self._call_gemini(prompt)

    async def a_generate(self, prompt: str) -> str:
        return self._call_gemini(prompt)