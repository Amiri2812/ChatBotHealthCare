"""Publish only allowlisted LLM evaluation metadata and aggregate metrics to MLflow."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

from src.common.config import PROJECT_ROOT
from src.llm.evaluate_llm import CONFIGS, SCORE_FIELDS

STATUSES = frozenset({
    "generated", "external_disabled", "no_evidence", "retrieval_error", "empty_output",
    "provider_configuration_error", "provider_unavailable", "generation_error",
})


def _safe_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/+-]{0,159}", value):
        raise ValueError("Invalid metadata identifier")
    if "://" in value or value.count("/") > 1 or ":/" in value:
        raise ValueError("Paths and URLs are not metadata identifiers")
    return value


def _number(value, *, integer=False, maximum=None):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid numeric metric")
    if integer and (type(value) is not int):
        raise ValueError("Expected integer count")
    if maximum is not None and value > maximum:
        raise ValueError("Metric outside allowed range")
    return value


def _hash(value, length=64):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{" + str(length) + r"}", value):
        raise ValueError("Invalid version hash")
    return value.lower()


def _aggregate(prefix, block):
    metrics = {prefix + ".cases": _number(block["cases"], integer=True)}
    statuses = block["statuses"]
    if not isinstance(statuses, dict) or any(k not in STATUSES for k in statuses):
        raise ValueError("Unknown status")
    for status, count in statuses.items():
        metrics[f"{prefix}.status_{status}"] = _number(count, integer=True)
    if sum(statuses.values()) != block["cases"]:
        raise ValueError("Inconsistent status counts")
    latency = block.get("mean_generation_latency_ms")
    if latency is not None:
        metrics[prefix + ".mean_generation_latency_ms"] = _number(latency)
    for field in ("citation_valid", "language_match"):
        item = block["automatic"][field]
        metrics[f"{prefix}.{field}.n"] = _number(item["n"], integer=True)
        if item.get("rate") is not None:
            metrics[f"{prefix}.{field}.rate"] = _number(item["rate"], maximum=1)
    for field in SCORE_FIELDS:
        item = block["human"][field]
        metrics[f"{prefix}.human.{field}.n"] = _number(item["n"], integer=True)
        if item.get("mean") is not None:
            metrics[f"{prefix}.human.{field}.mean"] = _number(
                item["mean"], maximum=1 if field == "hallucination" else 5)
    return metrics


def build_payload(metadata, summary, model_versions=None):
    """Construct an allowlisted payload. Never read results.jsonl or scores.csv."""
    versions = model_versions or {}
    if not isinstance(summary, dict) or not summary or any(k not in CONFIGS for k in summary):
        raise ValueError("Unknown or empty configuration summary")
    if metadata.get("split") not in ("validation", "test"):
        raise ValueError("Invalid split")
    created = datetime.fromisoformat(metadata["created_utc"])
    if created.tzinfo is None:
        raise ValueError("Evaluation timestamp must include a timezone")
    created = created.astimezone(timezone.utc).isoformat()
    payload = {}
    for config, block in summary.items():
        provider = "gemini" if config.startswith("gemini_") else "medgemma"
        rag = config.endswith("_rag") and not config.endswith("_no_rag")
        params = {
            "provider": provider, "model_id": _safe_name(metadata[provider + "_model"]),
            "model_version": _safe_name(versions.get(provider, "unresolved")),
            "split": metadata["split"], "rag": str(rag).lower(),
            "evaluation_created_utc": created,
            "dataset_sha256": _hash(metadata["dataset_sha256"]),
            "prompt_version": _safe_name(metadata["prompt_version"] if rag else metadata["no_rag_prompt_version"]),
            "temperature": _number(metadata["temperature"], maximum=1),
            "max_output_tokens": _number(metadata["max_output_tokens"], integer=True),
        }
        if metadata.get("git_revision"):
            params["git_revision"] = _hash(metadata["git_revision"], 40)
        if provider == "medgemma" and metadata.get("medgemma_backend"):
            params["medgemma_backend"] = _safe_name(metadata["medgemma_backend"])
        if rag:
            params["corpus_sha256"] = _hash(metadata["corpus_sha256"])
            for key in ("selected_rag_sha256",):
                if metadata.get(key):
                    params[key] = _hash(metadata[key])
            for key in ("top_k", "max_context_characters"):
                params[key] = _number(metadata[key], integer=True)
            if metadata.get("embedding_model_setting"):
                params["embedding_model_setting"] = _safe_name(metadata["embedding_model_setting"])
        metrics = _aggregate("overall", block["overall"])
        languages = block["by_language"]
        if not isinstance(languages, dict) or any(k not in ("fr", "en", "ar") for k in languages):
            raise ValueError("Unknown language")
        for lang, group in languages.items():
            metrics.update(_aggregate(lang, group))
        payload[config] = {"params": params, "metrics": metrics}
    return payload


def tracking_uri(value=None, *, allow_remote=False):
    uri = value or os.environ.get("MLFLOW_TRACKING_URI") or (
        "sqlite:///" + (PROJECT_ROOT / "mlruns" / "chatbothealthcare-llm.db").as_posix()
    )
    if uri.startswith("sqlite:///") and not any(c in uri for c in ("?", "#", "@")):
        path = uri[len("sqlite:///"):]
        if not path or path == ":memory:" or path.startswith("//"):
            raise ValueError("Use a local SQLite file")
        return uri
    parsed = urlsplit(uri)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username
            or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("Use a local SQLite URI or an HTTP(S) tracking server without credentials in the URI")
    if parsed.hostname not in ("localhost", "127.0.0.1", "::1") and not allow_remote:
        raise ValueError("Remote tracking requires --allow-remote")
    return uri


def publish(payload, client, experiment_name):
    """Create one run per configuration, skipping identical finished runs."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", experiment_name):
        raise ValueError("Invalid experiment name")
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        try:
            experiment_id = client.create_experiment(experiment_name)
        except Exception:
            experiment = client.get_experiment_by_name(experiment_name)
            if experiment is None:
                raise
            experiment_id = experiment.experiment_id
    else:
        experiment_id = experiment.experiment_id
    outcomes = {}
    for config, data in payload.items():
        encoded = json.dumps([config, data], sort_keys=True, allow_nan=False).encode("utf-8")
        fingerprint = sha256(encoded).hexdigest()
        matches = client.search_runs([experiment_id],
            filter_string=f"tags.`chatbot.fingerprint` = '{fingerprint}'", max_results=100)
        if any(run.info.status == "FINISHED" for run in matches):
            outcomes[config] = "already_logged"
            continue
        run = client.create_run(experiment_id, tags={
            "mlflow.runName": f"{config}_{fingerprint[:8]}",
            "chatbot.fingerprint": fingerprint,
            "chatbot.configuration": config,
        })
        run_id = run.info.run_id
        try:
            for key, value in data["params"].items():
                client.log_param(run_id, key, str(value), synchronous=True)
            for key, value in data["metrics"].items():
                client.log_metric(run_id, key, float(value), synchronous=True)
            client.set_terminated(run_id, status="FINISHED")
        except Exception:
            try:
                client.set_terminated(run_id, status="FAILED")
            except Exception:
                pass
            raise
        outcomes[config] = "logged"
    return outcomes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--experiment", default="ChatBotHealthCare-LLM")
    parser.add_argument("--tracking-uri")
    parser.add_argument("--allow-remote", action="store_true")
    parser.add_argument("--model-versions", type=Path,
                        help="Optional JSON mapping provider to verified model revision")
    parser.add_argument("--publish", action="store_true", help="Write to MLflow; otherwise preview only")
    args = parser.parse_args(argv)
    try:
        metadata = json.loads((args.run_dir / "metadata.json").read_text(encoding="utf-8-sig"))
        summary = json.loads((args.run_dir / "summary.json").read_text(encoding="utf-8-sig"))
        versions = json.loads(args.model_versions.read_text(encoding="utf-8-sig")) if args.model_versions else {}
        if not isinstance(versions, dict) or any(k not in ("gemini", "medgemma") for k in versions):
            raise ValueError("Invalid model versions")
        payload = build_payload(metadata, summary, versions)
        if not args.publish:
            print(json.dumps(payload, indent=2, allow_nan=False))
            return 0
        uri = tracking_uri(args.tracking_uri, allow_remote=args.allow_remote)
        if uri.startswith("sqlite:///"):
            Path(uri[len("sqlite:///"):]).parent.mkdir(parents=True, exist_ok=True)
        try:
            from mlflow.tracking import MlflowClient
        except ImportError:
            parser.exit(2, "MLflow is not installed. Install it in the project environment.\n")
        client = MlflowClient(tracking_uri=uri)
        outcomes = publish(payload, client, args.experiment)
        print(json.dumps(outcomes, indent=2))
        return 0
    except Exception:
        # Backend errors may contain credentials or local paths.
        parser.exit(2, "Tracking failed. Check summary, metadata, URI and MLflow access.\n")


if __name__ == "__main__":
    raise SystemExit(main())
