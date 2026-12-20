import argparse
import hashlib
import json

from pathlib import Path

import chromadb

from src.rag.chunking import (
    load_corpus,
    chunk_corpus,
    MODEL_CONFIGS,
    DEFAULT_MODEL
)

from src.rag.embeddings import EmbeddingModel


ROOT = Path(__file__).resolve().parents[2]

VECTORSTORE_PATH = ROOT / "artifacts/vectorstore"


def get_corpus_version(corpus_path):
    """Generate a unique fingerprint for the corpus."""

    return hashlib.sha256(
        Path(corpus_path).read_bytes()
    ).hexdigest()


class VectorStore:

    def __init__(
        self,
        embedding_model,
        corpus_version,
        chunk_size=400,
        overlap=40,
        strategy="fixed",
        persist_path=VECTORSTORE_PATH
    ):

        self.embedding_model = embedding_model

        self.identity = {
            "schema_version": 1,
            "model_name": embedding_model.model_name,
            "dimension": embedding_model.dimension,
            "corpus_version": corpus_version,
            "chunk_size": chunk_size,
            "overlap": overlap,
            "strategy": strategy
        }

        config_hash = hashlib.sha256(
            json.dumps(
                self.identity,
                sort_keys=True
            ).encode("utf-8")
        ).hexdigest()[:24]

        self.collection_name = f"rag-{config_hash}"

        self.client = chromadb.PersistentClient(
            path=str(persist_path)
        )

    def _create_collection(self):

        return self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=None,
            configuration={
                "hnsw": {"space": "cosine"}
            },
            metadata={
                **self.identity,
                "status": "building"
            }
        )

    def build_index(
        self,
        chunks,
        batch_size=128,
        rebuild=False
    ):

        chunks = list(chunks)

        if batch_size <= 0:
            raise ValueError("Invalid batch size")

        ids = [chunk["chunk_id"] for chunk in chunks]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate chunk identifiers")

        collection = self._create_collection()

        if rebuild:

            self.client.delete_collection(
                name=self.collection_name
            )

            collection = self._create_collection()

        metadata = collection.metadata or {}

        if any(
            metadata.get(key) != value
            for key, value in self.identity.items()
        ):
            raise RuntimeError("Incompatible collection")

        # Reuse an already completed index
        if (
            metadata.get("status") == "ready"
            and metadata.get("expected_count") == len(chunks)
            and collection.count() == len(chunks)
        ):
            return collection

        collection.modify(metadata={
            **self.identity,
            "status": "building",
            "expected_count": len(chunks)
        })

        for start in range(0, len(chunks), batch_size):

            batch = chunks[start:start + batch_size]

            documents = [
                chunk["content"]
                for chunk in batch
            ]

            embeddings = (
                self.embedding_model.encode_passages(documents)
            )

            metadatas = [
                {
                    key: value
                    for key, value in chunk.items()
                    if key not in {"content", "chunk_id"}
                    and isinstance(value, (str, int, float, bool))
                }
                for chunk in batch
            ]

            collection.upsert(
                ids=[
                    chunk["chunk_id"]
                    for chunk in batch
                ],
                documents=documents,
                embeddings=embeddings.tolist(),
                metadatas=metadatas
            )

        if collection.count() != len(chunks):

            raise RuntimeError(
                "Index contains unexpected records. "
                "Rebuild the collection."
            )

        collection.modify(metadata={
            **self.identity,
            "status": "ready",
            "expected_count": len(chunks)
        })

        return collection

    def load_index(self):

        collection = self.client.get_collection(
            name=self.collection_name,
            embedding_function=None
        )

        metadata = collection.metadata or {}

        if any(
            metadata.get(key) != value
            for key, value in self.identity.items()
        ):
            raise RuntimeError("Incompatible index")

        if (
            metadata.get("status") != "ready"
            or collection.count() != metadata.get("expected_count")
        ):
            raise RuntimeError("Index is incomplete")

        return collection


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=list(MODEL_CONFIGS)
    )

    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=40)

    parser.add_argument(
        "--strategy",
        choices=["fixed", "paragraph"],
        default="fixed"
    )

    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--mock", action="store_true")

    args = parser.parse_args()

    if args.mock:

        corpus_path = (
            ROOT / "tests/rag/fixtures/medical_corpus_mock.jsonl"
        )

        persist_path = VECTORSTORE_PATH / "mock"

    else:

        corpus_path = (
            ROOT / "data/processed/medical_corpus.jsonl"
        )

        persist_path = VECTORSTORE_PATH

    documents = load_corpus(corpus_path)

    if not args.mock and any(
        doc["source"] == "MOCK"
        for doc in documents
    ):
        raise ValueError("Mock sources in production corpus")

    chunks = chunk_corpus(
        documents,
        model_name=args.model,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        strategy=args.strategy
    )

    model = EmbeddingModel(model_name=args.model)

    store = VectorStore(
        embedding_model=model,
        corpus_version=get_corpus_version(corpus_path),
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        strategy=args.strategy,
        persist_path=persist_path
    )

    collection = store.build_index(
        chunks,
        rebuild=args.rebuild
    )

    print("Collection:", store.collection_name)
    print("Indexed chunks:", collection.count())


if __name__ == "__main__":
    main()