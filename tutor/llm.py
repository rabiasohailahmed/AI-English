"""Thin, provider-neutral LLM client (Anthropic or OpenAI) with friendly error messages."""
from __future__ import annotations

import json
import re
from typing import Any

from .config import get_settings, resolve_provider


class LLMError(Exception):
    """Raised with a user-presentable message when the AI service cannot be used."""


def provider() -> str:
    return resolve_provider(get_settings())


def is_available() -> bool:
    return provider() != "none"


def model_name() -> str:
    s = get_settings()
    p = provider()
    return s.anthropic_model if p == "anthropic" else s.openai_model if p == "openai" else ""


def _anthropic(system: str, messages: list[dict], max_tokens: int) -> str:
    s = get_settings()
    try:
        import anthropic
    except ImportError as exc:
        raise LLMError("The 'anthropic' package is not installed. Run: pip install anthropic") from exc
    client = anthropic.Anthropic(api_key=s.anthropic_api_key, timeout=90.0, max_retries=2)
    try:
        resp = client.messages.create(model=s.anthropic_model, max_tokens=max_tokens,
                                      system=system, messages=messages)
    except anthropic.AuthenticationError as exc:
        raise LLMError("The Anthropic API key was rejected. Check ANTHROPIC_API_KEY in your .env file.") from exc
    except anthropic.RateLimitError as exc:
        raise LLMError("The AI service is rate-limiting requests. Please wait a minute and try again.") from exc
    except anthropic.APIConnectionError as exc:  # includes timeouts
        raise LLMError("Could not reach the AI service. Check your internet connection and try again.") from exc
    except anthropic.APIStatusError as exc:
        raise LLMError(f"The AI service returned an error ({exc.status_code}): {str(exc.message)[:200]}") from exc
    return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")


def _openai(system: str, messages: list[dict], max_tokens: int) -> str:
    s = get_settings()
    try:
        import openai
    except ImportError as exc:
        raise LLMError("The 'openai' package is not installed. Run: pip install openai") from exc
    client = openai.OpenAI(api_key=s.openai_api_key, timeout=90.0, max_retries=2)
    try:
        resp = client.chat.completions.create(
            model=s.openai_model, max_completion_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, *messages])
    except openai.AuthenticationError as exc:
        raise LLMError("The OpenAI API key was rejected. Check OPENAI_API_KEY in your .env file.") from exc
    except openai.RateLimitError as exc:
        raise LLMError("The AI service is rate-limiting requests (or the account is out of credit).") from exc
    except openai.APIConnectionError as exc:
        raise LLMError("Could not reach the AI service. Check your internet connection and try again.") from exc
    except openai.APIStatusError as exc:
        raise LLMError(f"The AI service returned an error ({exc.status_code}): {str(exc.message)[:200]}") from exc
    return resp.choices[0].message.content or ""


def chat(system: str, messages: list[dict], max_tokens: int = 2000) -> str:
    p = provider()
    if p == "anthropic":
        return _anthropic(system, messages, max_tokens)
    if p == "openai":
        return _openai(system, messages, max_tokens)
    raise LLMError("No AI API key is configured (see .env.example). The app is running in limited mode.")


def complete(system: str, user: str, max_tokens: int = 2000) -> str:
    return chat(system, [{"role": "user", "content": user}], max_tokens)


def parse_json(text: str) -> Any:
    """Parse JSON from a model reply, tolerating code fences and surrounding prose."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    for open_c, close_c in (("[", "]"), ("{", "}")):
        a, b = cleaned.find(open_c), cleaned.rfind(close_c)
        if a != -1 and b > a:
            try:
                return json.loads(cleaned[a:b + 1])
            except json.JSONDecodeError:
                continue
    raise LLMError("The AI returned an answer in an unexpected format.")


def complete_json(system: str, user: str, max_tokens: int = 3000) -> Any:
    last: LLMError | None = None
    for attempt in range(2):
        prompt = user if attempt == 0 else user + "\n\nIMPORTANT: reply with valid JSON only – no prose, no code fences."
        try:
            return parse_json(complete(system, prompt, max_tokens))
        except LLMError as exc:
            last = exc
            if "unexpected format" not in str(exc):
                raise
    raise last or LLMError("The AI returned an unreadable answer.")
