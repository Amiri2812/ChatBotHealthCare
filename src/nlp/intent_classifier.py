
"""Multilingual intent classification using TF-IDF and Logistic Regression."""

from typing import Iterable

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)

from src.nlp.vectorization import TextVectorizer
from src.nlp.preprocessing import preprocess_text


class IntentClassifier:
    """Classify French, English and Arabic healthcare chatbot intents."""

    def __init__(self, max_features: int = 10000) -> None:
        self.vectorizer = TextVectorizer(max_features=max_features)

        self.model = LogisticRegression(
            max_iter=1000,
            random_state=42,
        )

        self.is_fitted = False

    def fit(
        self,
        texts: Iterable[str],
        labels: Iterable[str],
    ) -> "IntentClassifier":
        """Train the classifier using preprocessed texts and labels."""

        texts = list(texts)
        labels = list(labels)

        if not texts or not labels:
            raise ValueError("Texts and labels cannot be empty.")

        if len(texts) != len(labels):
            raise ValueError("Texts and labels must have the same length.")

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Every text must be a non-empty string.")

        if any(not isinstance(label, str) or not label.strip() for label in labels):
            raise ValueError("Every label must be a non-empty string.")

        # Preprocess texts before vectorization and training.
        processed_texts = [
            preprocess_text(text) for text in texts
        ]

        features = self.vectorizer.fit_transform(processed_texts)
        self.model.fit(features, labels)

        self.is_fitted = True
        return self

    def predict(self, texts: Iterable[str]) -> list[str]:
        """Predict an intent for each input text."""

        self._check_fitted()

        texts = list(texts)

        if not texts:
            raise ValueError("Texts cannot be empty.")

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Every text must be a non-empty string.")

        # Apply the same preprocessing used during training.
        processed_texts = [
            preprocess_text(text) for text in texts
        ]

        features = self.vectorizer.transform(processed_texts)
        return self.model.predict(features).tolist()

    def predict_one(self, text: str) -> dict:
        """Predict the intent and estimated model confidence for one text."""

        self._check_fitted()

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text must be a non-empty string.")

        # Preprocess the input before prediction.
        processed_text = preprocess_text(text)

        features = self.vectorizer.transform([processed_text])

        probabilities = self.model.predict_proba(features)[0]
        best_index = probabilities.argmax()

        return {
            "intent": str(self.model.classes_[best_index]),
            "confidence": float(probabilities[best_index]),
        }

    def evaluate(
        self,
        texts: Iterable[str],
        true_labels: Iterable[str],
    ) -> dict:
        """Evaluate the fitted classifier on a separate test dataset."""

        self._check_fitted()

        texts = list(texts)
        true_labels = list(true_labels)

        if not texts or not true_labels:
            raise ValueError("Test texts and labels cannot be empty.")

        if len(texts) != len(true_labels):
            raise ValueError("Texts and labels must have the same length.")

        predictions = self.predict(texts)

        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels,
            predictions,
            average="macro",
            zero_division=0,
        )

        return {
            "accuracy": float(accuracy_score(true_labels, predictions)),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "classification_report": classification_report(
                true_labels,
                predictions,
                zero_division=0,
            ),
        }

    def _check_fitted(self) -> None:
        """Ensure the model has been trained before prediction."""

        if not self.is_fitted:
            raise RuntimeError(
                "The classifier must be trained before prediction."
            )
