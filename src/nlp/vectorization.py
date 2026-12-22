
"""Text vectorization utilities for multilingual intent classification."""

from typing import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer


class TextVectorizer:
    """TF-IDF vectorizer for French, English and Arabic text."""

    def __init__(
        self,
        max_features: int = 10000,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 1,
    ) -> None:
        if max_features <= 0:
            raise ValueError("max_features must be positive.")
        if min_df <= 0:
            raise ValueError("min_df must be positive.")

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents=None,
            analyzer="word",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=ngram_range,
            max_features=max_features,
            min_df=min_df,
            sublinear_tf=True,
        )

        self.is_fitted = False

    def fit(self, texts: Iterable[str]) -> "TextVectorizer":
        """Learn the vocabulary from training texts only."""
        texts = self._validate_texts(texts)
        self.vectorizer.fit(texts)
        self.is_fitted = True
        return self

    def transform(self, texts: Iterable[str]):
        """Transform texts using the learned vocabulary."""
        if not self.is_fitted:
            raise RuntimeError("The vectorizer must be fitted before transform().")

        texts = self._validate_texts(texts)
        return self.vectorizer.transform(texts)

    def fit_transform(self, texts: Iterable[str]):
        """Fit the vectorizer and transform training texts."""
        texts = self._validate_texts(texts)
        matrix = self.vectorizer.fit_transform(texts)
        self.is_fitted = True
        return matrix

    @staticmethod
    def _validate_texts(texts: Iterable[str]) -> list[str]:
        """Validate and normalize the input container."""
        if isinstance(texts, str):
            raise TypeError("texts must be an iterable of strings, not one string.")

        try:
            texts = list(texts)
        except TypeError as exc:
            raise TypeError("texts must be an iterable of strings.") from exc

        if not texts:
            raise ValueError("texts cannot be empty.")

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Every text must be a non-empty string.")

        return texts
