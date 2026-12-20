import re

import numpy as np
import pytest

import src.rag.chunking as chunking
import src.rag.embeddings as embeddings
import src.rag.retriever as retrieval

from src.rag.lexical_search import LexicalRetriever
from src.rag.vectorstore import VectorStore


class FakeTokenizer:

    model_max_length = 512

    def encode(self, text, add_special_tokens=True, **kwargs):

        count = len(text.split())

        if add_special_tokens:
            count += 2

        return list(range(count))

    def __call__(
        self,
        text,
        add_special_tokens=True,
        **kwargs
    ):

        if isinstance(text, list):

            return {
                "input_ids": [
                    self.encode(item, add_special_tokens)
                    for item in text
                ]
            }

        offsets = [
            match.span()
            for match in re.finditer(r"\S+", text)
        ]

        return {
            "input_ids": self.encode(text, add_special_tokens),
            "offset_mapping": offsets
        }


class FakeSentenceTransformer:

    max_seq_length = 512

    def __init__(self, *args, **kwargs):

        self.tokenizer = FakeTokenizer()

    def get_sentence_embedding_dimension(self):
        return 4

    def encode(self, texts, **kwargs):

        self.last_inputs = texts

        return np.array(
            [[1, 0, 0, 0] for _ in texts],
            dtype=np.float32
        )


class FakeEmbeddingModel:

    model_name = "intfloat/multilingual-e5-small"
    dimension = 4

    def encode_query(self, text):

        text = text.lower()

        concepts = [
            ["diabète", "diabetes", "السكري"],
            ["asthme", "asthma", "الربو"],
            ["hypertension", "blood pressure", "ضغط الدم"]
        ]

        vector = np.zeros(4, dtype=np.float32)

        for i, terms in enumerate(concepts):

            if any(term in text for term in terms):

                vector[i] = 1
                return vector

        vector[3] = 1

        return vector

    def encode_passages(self, passages):

        return np.array([
            self.encode_query(text)
            for text in passages
        ])


@pytest.fixture
def chunks():

    documents = [
        ("doc_1", "fr", "Le diabète et la glycémie"),
        ("doc_2", "en", "Information about asthma"),
        ("doc_3", "ar", "معلومات عن ارتفاع ضغط الدم")
    ]

    return [
        {
            "chunk_id": f"{doc_id}_0",
            "doc_id": doc_id,
            "content": content,
            "language": language,
            "title": content,
            "source": "MOCK",
            "url": f"https://example.invalid/{doc_id}",
            "category": "medical",
            "chunk_index": 0
        }
        for doc_id, language, content in documents
    ]


def test_chunking(monkeypatch, chunks):

    monkeypatch.setattr(
        chunking,
        "get_tokenizer",
        lambda model: FakeTokenizer()
    )

    document = {
        **chunks[0],
        "content": "un deux trois quatre cinq six sept huit neuf dix"
    }

    results = chunking.chunk_document(
        document,
        chunk_size=8,
        overlap=2
    )

    assert len(results) > 1

    assert all(
        result["doc_id"] == document["doc_id"]
        for result in results
    )

    assert all(
        result["token_count"] <= 8
        for result in results
    )

    assert results[0]["content"].split()[-2:] == (
        results[1]["content"].split()[:2]
    )


def test_embeddings(monkeypatch):

    monkeypatch.setattr(
        embeddings,
        "SentenceTransformer",
        FakeSentenceTransformer
    )

    model = embeddings.EmbeddingModel()

    vectors = model.encode_passages(["Le diabète"])

    assert vectors.shape == (1, 4)

    assert model.model.last_inputs == ["passage: Le diabète"]

    vector = model.encode_query("Diabetes")

    assert vector.shape == (4,)

    assert model.model.last_inputs == ["query: Diabetes"]


@pytest.mark.parametrize("method", ["tfidf", "bm25"])
def test_lexical_search(chunks, method):

    retriever = LexicalRetriever(chunks, method=method)

    assert retriever.search(
        "diabète", "fr"
    )[0]["doc_id"] == "doc_1"

    assert retriever.search(
        "asthma", "en"
    )[0]["doc_id"] == "doc_2"

    assert retriever.search(
        "ضغط الدم", "ar"
    )[0]["doc_id"] == "doc_3"

    assert retriever.search(
        "unrelatedword", "en"
    ) == []

    assert LexicalRetriever(
        [], method=method
    ).search("diabète", "fr") == []


def test_vectorstore_semantic_hybrid(tmp_path, chunks):

    model = FakeEmbeddingModel()

    store = VectorStore(
        embedding_model=model,
        corpus_version="test-corpus",
        persist_path=tmp_path
    )

    collection = store.build_index(chunks)

    assert collection.count() == 3

    # Repeated indexing must not create duplicates
    store.build_index(chunks)

    assert collection.count() == 3

    # Reopen persistent index
    reopened = VectorStore(
        embedding_model=model,
        corpus_version="test-corpus",
        persist_path=tmp_path
    )

    semantic = retrieval.SemanticRetriever(
        reopened,
        min_similarity=0.5
    )

    # Cross-lingual retrieval
    assert semantic.search(
        "diabetes", "en"
    )[0]["doc_id"] == "doc_1"

    assert semantic.search(
        "الربو", "ar"
    )[0]["doc_id"] == "doc_2"

    assert semantic.search(
        "hypertension", "fr"
    )[0]["doc_id"] == "doc_3"

    assert semantic.search("unrelatedword", "en") == []

    lexical = LexicalRetriever(chunks, method="bm25")

    hybrid = retrieval.HybridRetriever(
        semantic,
        lexical
    )

    results = hybrid.search("diabète", "fr")

    assert results[0]["doc_id"] == "doc_1"

    ids = [result["chunk_id"] for result in results]

    assert len(ids) == len(set(ids))


def test_empty_index(tmp_path):

    store = VectorStore(
        embedding_model=FakeEmbeddingModel(),
        corpus_version="empty-corpus",
        persist_path=tmp_path
    )

    store.build_index([])

    retriever = retrieval.SemanticRetriever(store)

    assert retriever.search("diabète", "fr") == []


def test_public_retrieve(monkeypatch, chunks):

    class StubRetriever:

        def search(self, query, language, top_k):

            return [{
                **chunks[0],
                "source": "TEST_ONLY",
                "similarity": 0.8,
                "score": 0.82
            }]

    config = {
        "method": "semantic",
        "top_k": 5,
        "min_evidence": 0.7
    }

    monkeypatch.setattr(
        retrieval,
        "_load_selected_retriever",
        lambda: (StubRetriever(), config)
    )

    results = retrieval.retrieve("diabète", "fr")

    assert len(results) == 1

    assert set(results[0]) == {
        "chunk_id", "doc_id", "content",
        "title", "source", "url", "language", "score"
    }

    config["min_evidence"] = 0.9

    assert retrieval.retrieve("diabète", "fr") == []