"""Provider-agnostic LLM adapter configured via environment variables.

Supports Gemini, OpenAI, Groq, and local Ollama, with automatic graceful
fallback when no API key is set or when an API request fails.
"""
from __future__ import annotations

import requests

from config import get_llm_config

_HTTP_SESSION = requests.Session()


def is_llm_configured():
    """Return True if an LLM provider is configured and ready to attempt calls."""
    cfg = get_llm_config()
    if cfg["provider"] in ("none", ""):
        return False
    if cfg["provider"] == "ollama":
        return True
    return bool(cfg["api_key"])


def generate_grounded_reply(system_prompt, user_prompt, timeout=12):
    """Call the configured LLM provider or return fallback=True on failure/absence."""
    cfg = get_llm_config()
    provider = cfg["provider"]
    api_key = cfg["api_key"]
    model = cfg["model"]
    base_url = cfg["base_url"]

    if provider in ("none", "") or (provider != "ollama" and not api_key):
        return {
            "text": None,
            "provider_used": "local-fallback",
            "fallback": True,
            "error": "No LLM API key configured.",
        }

    try:
        if provider == "gemini":
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model}:generateContent?key={api_key}"
            )
            payload = {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": 0.3, "maxOutputTokens": 450},
            }
            resp = _HTTP_SESSION.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            text = (
                data.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
                .strip()
            )
            if text:
                return {"text": text, "provider_used": f"gemini:{model}", "fallback": False, "error": None}

        elif provider in ("openai", "groq", "ollama"):
            endpoints = {
                "openai": "https://api.openai.com/v1/chat/completions",
                "groq": "https://api.groq.com/openai/v1/chat/completions",
                "ollama": (base_url.rstrip("/") + "/chat/completions")
                if base_url
                else "http://localhost:11434/v1/chat/completions",
            }
            url = base_url if (provider != "ollama" and base_url) else endpoints[provider]
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.3,
                "max_tokens": 450,
            }
            resp = _HTTP_SESSION.post(url, headers=headers, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            text = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )
            if text:
                return {"text": text, "provider_used": f"{provider}:{model}", "fallback": False, "error": None}

        return {
            "text": None,
            "provider_used": "local-fallback",
            "fallback": True,
            "error": f"Empty or unsupported response from provider '{provider}'.",
        }
    except Exception as exc:
        return {
            "text": None,
            "provider_used": "local-fallback",
            "fallback": True,
            "error": str(exc),
        }
