import re
import unicodedata
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi


def normalize_text(text):
    """Normalize French, English and Arabic texts."""

    text = unicodedata.normalize("NFC", text).casefold()

    # Remove Arabic diacritics and tatweel
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text)

    return text


def tokenize(text):
    """Tokenize without removing negations or medical terms."""

    text = normalize_text(text)

    return re.findall(
        r"\d+(?:[.,]\d+)?|[^\W_]+",
        text,
        flags=re.UNICODE
    )


class LexicalRetriever:

    def __init__(self, chunks, method="tfidf"):

        if method not in {"tfidf", "bm25"}:
            raise ValueError("Unsupported retrieval method")

        self.method = method
        self.chunks = []
        self.tokenized_corpus = []

        for chunk in chunks:

            tokens = tokenize(chunk["content"])

            if tokens:
                self.chunks.append(chunk)
                self.tokenized_corpus.append(tokens)

        self.vectorizer = None
        self.tfidf_matrix = None
        self.bm25 = None

        if not self.chunks:
            return

        if method == "tfidf":

            self.vectorizer = TfidfVectorizer(
                tokenizer=tokenize,
                token_pattern=None,
                lowercase=False,
                ngram_range=(1, 2),
                norm="l2"
            )

            self.tfidf_matrix = self.vectorizer.fit_transform(
                [chunk["content"] for chunk in self.chunks]
            )

        else:

            self.bm25 = BM25Okapi(self.tokenized_corpus)

            self.token_sets = [
                set(tokens)
                for tokens in self.tokenized_corpus
            ]

    def search(self, query, language=None, top_k=5):

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query_tokens = tokenize(query)

        if not self.chunks or not query_tokens:
            return []

        if self.method == "tfidf":

            query_vector = self.vectorizer.transform([query])

            scores = cosine_similarity(
                query_vector,
                self.tfidf_matrix
            ).flatten()

            candidates = np.flatnonzero(scores > 0).tolist()

        else:

            scores = self.bm25.get_scores(query_tokens)

            query_terms = set(query_tokens)

            candidates = [
                i
                for i, terms in enumerate(self.token_sets)
                if query_terms.intersection(terms)
            ]

        ranked_indices = sorted(
            candidates,
            key=lambda i: (
                -float(scores[i]),
                self.chunks[i]["language"] != language,
                self.chunks[i]["chunk_id"]
            )
        )[:top_k]

        results = []

        for idx in ranked_indices:

            chunk = self.chunks[idx]

            results.append({
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "content": chunk["content"],
                "title": chunk["title"],
                "source": chunk["source"],
                "url": chunk["url"],
                "language": chunk["language"],
                "score": float(scores[idx])
            })

        return results