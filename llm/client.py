"""Configurable LLM client supporting Gemini (`google-genai`) and OpenAI.

Always loads API keys from `.env` or Streamlit secrets via `utils/config.py`.
Raises explicit errors or returns `(None, error_reason)` — never silently fails
and never fabricates predictions.
"""

from __future__ import annotations

import json
import re
from typing import Any

from utils.config import get_gemini_model, get_llm_provider, get_secret


def is_llm_configured() -> tuple[bool, str]:
    """Check whether a valid non-placeholder API key exists for the active provider."""
    provider = get_llm_provider()
    env_var = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
    key = get_secret(env_var)
    if not key or key.lower().startswith("your_"):
        return False, f"{env_var} is not configured."
    return True, provider


def call_llm_text(prompt: str, temperature: float = 0.2, timeout_ms: int = 25_000) -> str:
    """Send a prompt to the configured LLM provider and return plain text."""
    provider = get_llm_provider()
    if provider == "gemini":
        api_key = get_secret("GEMINI_API_KEY")
        if not api_key or api_key.lower().startswith("your_"):
            raise EnvironmentError("GEMINI_API_KEY is not configured in `.env` or Streamlit secrets.")
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        resp = client.models.generate_content(
            model=get_gemini_model(),
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature),
        )
        return (resp.text or "").strip()

    if provider == "openai":
        api_key = get_secret("OPENAI_API_KEY")
        if not api_key or api_key.lower().startswith("your_"):
            raise EnvironmentError("OPENAI_API_KEY is not configured in `.env` or Streamlit secrets.")
        from openai import OpenAI  # type: ignore

        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=get_secret("OPENAI_MODEL", "gpt-4o-mini") or "gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        return (resp.choices[0].message.content or "").strip()

    raise ValueError(f"Unsupported LLM_PROVIDER '{provider}'. Expected 'gemini' or 'openai'.")


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract the first JSON object from an LLM reply (handles fenced code blocks)."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Could not parse JSON object from LLM response: {raw_text[:200]}")
