"""Load and validate project settings without exposing credentials."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping
import os

import yaml
from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    project_name: str
    languages: tuple[str, ...]
    provider: str
    allow_external: bool
    gemini_model: str
    timeout_seconds: int
    medgemma_model: str
    medgemma_device: str
    local_files_only: bool
    corpus_path: Path
    evaluation_path: Path
    vectorstore_path: Path
    embedding_model: str
    comparison_embedding_model: str
    top_k: int
    max_top_k: int
    temperature: float
    max_output_tokens: int
    max_context_characters: int
    max_history_messages: int
    chunk_size_tokens: int
    chunk_overlap_tokens: int
    gemini_api_key: str = field(repr=False)
    hf_token: str = field(repr=False)


def _mapping(value: object, name: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    return value


def _string(data: dict, key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value.strip()


def _integer(data: dict, key: str, minimum: int = 1) -> int:
    value = data.get(key)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")
    return value


def _boolean(value: object, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        if value.strip().lower() in {"true", "1", "yes", "on"}:
            return True
        if value.strip().lower() in {"false", "0", "no", "off"}:
            return False
    raise ValueError(f"{name} must be a boolean")


def _read_yaml(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as stream:
            result = yaml.safe_load(stream)
    except yaml.YAMLError:
        raise ValueError(f"Invalid YAML in {path.name}") from None
    return _mapping(result, path.name)


def load_settings(
    root: Path | None = None, environ: Mapping[str, str] | None = None
) -> Settings:
    """Read YAML and optional .env. Environment variables take precedence.

    No process environment variables are mutated. Pass environ={} in tests to
    isolate settings from the host environment.
    """
    root = Path(root).resolve() if root is not None else PROJECT_ROOT
    env_file = root / ".env"
    values = dict(dotenv_values(env_file, interpolate=False)) if env_file.is_file() else {}
    values.update(os.environ if environ is None else environ)

    config = _read_yaml(root / "config.yaml")
    params = _read_yaml(root / "params.yaml")
    project = _mapping(config.get("project"), "project")
    llm = _mapping(config.get("llm"), "llm")
    gemini = _mapping(llm.get("gemini"), "gemini")
    medgemma = _mapping(llm.get("medgemma"), "medgemma")
    rag = _mapping(config.get("rag"), "rag")
    generation = _mapping(params.get("generation"), "generation")
    context = _mapping(params.get("context"), "context")
    chunking = _mapping(params.get("chunking"), "chunking")

    languages = project.get("languages")
    if (not isinstance(languages, list) or not languages
            or any(not isinstance(lang, str) or lang not in {"fr", "en", "ar"} for lang in languages)
            or len(set(languages)) != len(languages)):
        raise ValueError("languages must contain unique supported language codes")

    provider = values.get("LLM_PROVIDER", _string(llm, "provider"))
    if provider not in {"gemini", "medgemma"}:
        raise ValueError("LLM_PROVIDER must be gemini or medgemma")
    allow_external = _boolean(values.get("ALLOW_EXTERNAL_LLM", llm.get("allow_external")), "allow_external")
    local_files_only = _boolean(medgemma.get("local_files_only"), "local_files_only")

    temperature = generation.get("temperature")
    if type(temperature) not in (int, float) or not 0 <= temperature <= 1:
        raise ValueError("temperature must be between 0 and 1")
    top_k = _integer(rag, "top_k")
    max_top_k = _integer(rag, "max_top_k")
    if top_k > max_top_k:
        raise ValueError("top_k must not exceed max_top_k")
    size = _integer(chunking, "size_tokens")
    overlap = _integer(chunking, "overlap_tokens", 0)
    if overlap >= size:
        raise ValueError("overlap_tokens must be less than size_tokens")

    def project_path(key: str) -> Path:
        path = Path(_string(rag, key))
        return (root / path).resolve()

    return Settings(
        project_name=_string(project, "name"),
        languages=tuple(languages),
        provider=provider,
        allow_external=allow_external,
        gemini_model=_string(gemini, "model"),
        timeout_seconds=_integer(gemini, "timeout_seconds"),
        medgemma_model=_string(medgemma, "model"),
        medgemma_device=_string(medgemma, "device"),
        local_files_only=local_files_only,
        corpus_path=project_path("corpus_path"),
        evaluation_path=project_path("evaluation_path"),
        vectorstore_path=project_path("vectorstore_path"),
        embedding_model=_string(rag, "embedding_model"),
        comparison_embedding_model=_string(rag, "comparison_embedding_model"),
        top_k=top_k,
        max_top_k=max_top_k,
        temperature=float(temperature),
        max_output_tokens=_integer(generation, "max_output_tokens"),
        max_context_characters=_integer(context, "max_characters"),
        max_history_messages=_integer(context, "max_history_messages", 0),
        chunk_size_tokens=size,
        chunk_overlap_tokens=overlap,
        gemini_api_key=values.get("GEMINI_API_KEY") or "",
        hf_token=values.get("HF_TOKEN") or "",
    )
