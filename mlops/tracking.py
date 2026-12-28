"""Enregistre l'évaluation du classificateur d'intentions dans MLflow."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "models" / "intent" / "evaluation.json"


def split_results(results):
    """Sépare les paramètres et les métriques (globales et par langue)."""
    keys = ("model", "dataset", "random_state", "train_examples",
            "test_examples", "dataset_status")
    params = {key: results[key] for key in keys}
    metrics = dict(results["metrics"])
    for language, block in results["language_metrics"].items():
        for name, value in block["metrics"].items():
            metrics[f"{language}_{name}"] = value
    return params, metrics


def main():
    import mlflow

    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    params, metrics = split_results(results)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    mlflow.set_experiment("ChatBotHealthCare-NLP")
    with mlflow.start_run(run_name="intent-classifier"):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(RESULTS))
    print("Évaluation enregistrée dans MLflow.")


if __name__ == "__main__":
    main()
