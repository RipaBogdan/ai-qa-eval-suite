import os
import re
import time
from typing import Literal, Optional

import anthropic
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

load_dotenv()

Provider = Literal["gemini", "claude", "mock"]


def ask_assistant(
    prompt: str,
    context: Optional[str] = None,
    provider: Provider = "gemini",
    system_prompt: str = (
        "Answer strictly based on the provided context when context is given. "
        "If the answer is not in the context, state clearly that it is not in the context."
    ),
    temperature: float = 0.2,
) -> str:
    """Sends a prompt (and optional grounding context) to Gemini, Claude, or a local mock."""
    full_prompt = prompt if not context else f"Context:\n{context}\n\nQuestion:\n{prompt}"

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Missing GEMINI_API_KEY in environment or .env")
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(api_version="v1beta"),
        )
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=full_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=temperature,
                    ),
                )
                return (response.text or "").strip()
            except APIError as exc:
                if exc.code in (429, 503) and attempt < max_attempts:
                    match = re.search(r"retry in ([0-9.]+)s", str(exc))
                    wait_seconds = float(match.group(1)) + 1.0 if match else (40.0 if exc.code == 429 else 3.0 * attempt)
                    time.sleep(min(wait_seconds, 65.0))
                    continue
                raise

    if provider == "claude":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("Missing ANTHROPIC_API_KEY in environment or .env")
        client = anthropic.Anthropic(api_key=api_key)
        message = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=512,
            temperature=temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": full_prompt}],
        )
        blocks = [b.text for b in message.content if getattr(b, "type", None) == "text"]
        return "\n".join(blocks).strip()

    if provider == "mock":
        lowered_prompt = prompt.lower()
        lowered_context = (context or "").lower()
        if "warranty" in lowered_prompt and "warranty" not in lowered_context:
            return "That information is not in the context."
        return (
            "Based on the provided context, scheduled maintenance happens on the "
            "first Sunday of each month from 02:00 to 04:00 UTC."
        )
    
    raise ValueError(f"Unsupported provider: {provider}")
    