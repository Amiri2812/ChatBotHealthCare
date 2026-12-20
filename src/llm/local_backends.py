"""Local HTTP adapters for llama.cpp server and Ollama."""
from dataclasses import dataclass
from ipaddress import ip_address
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit
import os

from dotenv import dotenv_values

from src.common.config import PROJECT_ROOT, Settings
from src.llm.base import LLMConfigurationError, LLMGenerationError, LLMUnavailableError


@dataclass(frozen=True)
class LocalBackendSettings:
    backend: str = "transformers"
    llama_cpp_url: str = "http://127.0.0.1:8080"
    llama_cpp_model: str = "medgemma"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "medgemma:4b"
    timeout_seconds: int = 300


def load_local_backend_settings(
    root: Path = PROJECT_ROOT, environ: Mapping[str, str] | None = None
) -> LocalBackendSettings:
    env_file = Path(root) / ".env"
    values = dict(dotenv_values(env_file, interpolate=False)) if env_file.is_file() else {}
    values.update(os.environ if environ is None else environ)
    backend = (values.get("MEDGEMMA_BACKEND") or "transformers").strip().lower()
    if backend not in {"transformers", "llama_cpp", "ollama"}:
        raise LLMConfigurationError("MEDGEMMA_BACKEND must be transformers, llama_cpp or ollama")
    try:
        timeout = int(values.get("LOCAL_LLM_TIMEOUT_SECONDS") or "300")
    except (ValueError, TypeError):
        raise LLMConfigurationError("Invalid local LLM timeout") from None
    if timeout < 1:
        raise LLMConfigurationError("Local LLM timeout must be positive")

    return LocalBackendSettings(
        backend=backend,
        llama_cpp_url=(values.get("LLAMA_CPP_URL") or "http://127.0.0.1:8080").strip(),
        llama_cpp_model=(values.get("LLAMA_CPP_MODEL") or "medgemma").strip(),
        ollama_url=(values.get("OLLAMA_URL") or "http://127.0.0.1:11434").strip(),
        ollama_model=(values.get("OLLAMA_MODEL") or "medgemma:4b").strip(),
        timeout_seconds=timeout,
    )


def _local_url(value: str) -> str:
    """Allow loopback HTTP endpoints only, without credentials or URL paths."""
    try:
        parsed = urlsplit(value)
        host = parsed.hostname
        port = parsed.port  # validates port syntax
        is_loopback = host == "localhost"
        if host and not is_loopback:
            is_loopback = ip_address(host).is_loopback
        if (parsed.scheme != "http" or not is_loopback or not host
                or parsed.username is not None or parsed.password is not None
                or parsed.path not in ("", "/") or parsed.query or parsed.fragment
                or (port is not None and not 1 <= port <= 65535)):
            raise ValueError
    except ValueError:
        raise LLMConfigurationError("Local LLM URL must be a loopback HTTP address") from None
    return value.rstrip("/")


def generate_with_server(
    local: LocalBackendSettings, settings: Settings, *, system_prompt: str, user_prompt: str
) -> str:
    try:
        import requests
    except ImportError:
        raise LLMConfigurationError("Install requests for local LLM servers") from None

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if local.backend == "llama_cpp":
        url = _local_url(local.llama_cpp_url) + "/v1/chat/completions"
        model = local.llama_cpp_model
        payload = {
            "model": model, "messages": messages, "stream": False,
            "temperature": settings.temperature, "max_tokens": settings.max_output_tokens,
        }
    elif local.backend == "ollama":
        url = _local_url(local.ollama_url) + "/api/chat"
        model = local.ollama_model
        if "cloud" in model.lower():
            raise LLMConfigurationError("Use a local Ollama model")
        payload = {
            "model": model, "messages": messages, "stream": False,
            "options": {"temperature": settings.temperature, "num_predict": settings.max_output_tokens},
        }
    else:
        raise LLMConfigurationError("Unsupported local LLM backend")
    if not model:
        raise LLMConfigurationError("Local LLM model name is missing")

    try:
        # Ignore proxy environment variables and never follow redirects.
        with requests.Session() as session:
            session.trust_env = False
            response = session.post(
                url, json=payload, timeout=local.timeout_seconds, allow_redirects=False
            )
    except requests.RequestException:
        raise LLMUnavailableError("Local LLM server is unreachable or timed out") from None

    if response.status_code in (401, 403):
        raise LLMConfigurationError("Local LLM server denied access")
    if response.status_code == 429 or response.status_code >= 500:
        raise LLMUnavailableError("Local LLM server is unavailable")
    if not 200 <= response.status_code < 300:
        raise LLMGenerationError("Local LLM server rejected the request")
    try:
        data = response.json()
        if local.backend == "llama_cpp":
            text = data["choices"][0]["message"]["content"]
        else:
            text = data["message"]["content"]
    except (ValueError, TypeError, KeyError, IndexError):
        raise LLMGenerationError("Invalid local LLM response") from None
    if not isinstance(text, str) or not text.strip():
        raise LLMGenerationError("Local LLM returned no usable text")
    return text.strip()
