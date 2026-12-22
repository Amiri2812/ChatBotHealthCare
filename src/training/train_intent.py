
"""Train and evaluate the multilingual intent classifier."""

import json
import joblib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.nlp.intent_classifier import IntentClassifier


ROOT_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT_DIR / "data" / "nlp" / "intents.csv"
RESULTS_DIR = ROOT_DIR / "models" / "intent"
RANDOM_STATE = 42


def load_dataset():
    """Load and validate the intent dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH)

    required_columns = {"id", "text", "language", "intent", "group_id"}

    if not required_columns.issubset(df.columns):
        raise ValueError("Dataset is missing required columns.")

    if df.empty or df[list(required_columns)].isnull().any().any():
        raise ValueError("Dataset contains empty or missing values.")

    return df


def split_dataset(df):
    """Split data while keeping each group entirely in one subset."""

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    train_indices, test_indices = next(
        splitter.split(df, groups=df["group_id"])
    )

    train_df = df.iloc[train_indices].copy()
    test_df = df.iloc[test_indices].copy()

    train_groups = set(train_df["group_id"])
    test_groups = set(test_df["group_id"])

    if train_groups.intersection(test_groups):
        raise RuntimeError("Data leakage detected between train and test.")

    if set(train_df["intent"]) != set(test_df["intent"]):
        raise RuntimeError(
            "Some intent classes are missing from train or test."
        )

    return train_df, test_df


def evaluate_by_language(classifier, test_df):
    """Evaluate the classifier separately for each language."""

    language_metrics = {}

    print("\nEvaluation by language")
    print("----------------------")

    for language in sorted(test_df["language"].unique()):
        language_df = test_df[test_df["language"] == language]

        lang_results = classifier.evaluate(
            language_df["text"].tolist(),
            language_df["intent"].tolist(),
        )

        language_metrics[language] = {
            "examples": len(language_df),
            "metrics": {
                key: lang_results[key]
                for key in ("accuracy", "precision", "recall", "f1_score")
            },
        }

        print(f"\nLanguage: {language}")
        print(f"Examples: {len(language_df)}")

        for metric in ("accuracy", "precision", "recall", "f1_score"):
            print(f"{metric}: {lang_results[metric]:.4f}")

    return language_metrics


def main():
    """Load data, train classifier, evaluate and save the model."""

    df = load_dataset()

    print(f"Dataset size: {len(df)}")
    print(f"Number of groups: {df['group_id'].nunique()}")

    train_df, test_df = split_dataset(df)

    print(f"Training examples: {len(train_df)}")
    print(f"Test examples: {len(test_df)}")
    print(f"Training groups: {train_df['group_id'].nunique()}")
    print(f"Test groups: {test_df['group_id'].nunique()}")

    classifier = IntentClassifier()

    classifier.fit(
        train_df["text"].tolist(),
        train_df["intent"].tolist(),
    )

    # Global evaluation
    metrics = classifier.evaluate(
        test_df["text"].tolist(),
        test_df["intent"].tolist(),
    )

    print("\nGlobal evaluation results")
    print("-------------------------")

    for metric in ("accuracy", "precision", "recall", "f1_score"):
        print(f"{metric}: {metrics[metric]:.4f}")

    print("\nClassification report:")
    print(metrics["classification_report"])

    # Evaluation for each language
    language_metrics = evaluate_by_language(classifier, test_df)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results = {
        "model": "TF-IDF + Logistic Regression",
        "dataset": str(DATASET_PATH.relative_to(ROOT_DIR)),
        "random_state": RANDOM_STATE,
        "train_examples": len(train_df),
        "test_examples": len(test_df),
        "train_groups": train_df["group_id"].nunique(),
        "test_groups": test_df["group_id"].nunique(),
        "metrics": {
            key: metrics[key]
            for key in ("accuracy", "precision", "recall", "f1_score")
        },
        "language_metrics": language_metrics,
        "dataset_status": "synthetic_provisional_human_review_pending",
    }

    # Save evaluation metrics
    evaluation_path = RESULTS_DIR / "evaluation.json"

    with open(evaluation_path, "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=4)

    print(f"\nResults saved to: {evaluation_path}")

    # Save trained classifier
    model_path = RESULTS_DIR / "intent_classifier.joblib"
    joblib.dump(classifier, model_path)

    print(f"Model saved to: {model_path}")


if __name__ == "__main__":
    main()
