import numpy as np

from sentence_transformers import SentenceTransformer
from src.rag.chunking import MODEL_CONFIGS, DEFAULT_MODEL


class EmbeddingModel:

    def __init__(
        self,
        model_name=DEFAULT_MODEL,
        batch_size=16,
        device=None
    ):

        if model_name not in MODEL_CONFIGS:
            raise ValueError("Unsupported embedding model")

        if batch_size <= 0:
            raise ValueError("Invalid batch size")

        self.model_name = model_name
        self.batch_size = batch_size

        self.model = SentenceTransformer(
            model_name,
            device=device
        )

        self.tokenizer = self.model.tokenizer

        self.dimension = (
            self.model.get_sentence_embedding_dimension()
        )

        self.max_length = min(
            MODEL_CONFIGS[model_name]["max_length"],
            self.model.max_seq_length
            or MODEL_CONFIGS[model_name]["max_length"]
        )

    def _prepare_text(self, text, is_query=False):

        text = text.strip()

        if not text:
            raise ValueError("Empty input text")

        if self.model_name == "intfloat/multilingual-e5-small":

            prefix = "query: " if is_query else "passage: "

            return prefix + text

        return text

    def _encode(self, texts, is_query=False):

        if not texts:

            return np.empty(
                (0, self.dimension),
                dtype=np.float32
            )

        all_embeddings = []

        for start in range(0, len(texts), self.batch_size):

            batch = texts[start:start + self.batch_size]

            prepared = [
                self._prepare_text(text, is_query)
                for text in batch
            ]

            encoded = self.tokenizer(
                prepared,
                add_special_tokens=True,
                truncation=False,
                padding=False,
                verbose=False
            )

            for input_ids in encoded["input_ids"]:

                if len(input_ids) > self.max_length:
                    raise ValueError(
                        "Input exceeds the model token limit"
                    )

            embeddings = self.model.encode(
                prepared,
                prompt="",
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False
            )

            all_embeddings.append(embeddings)

        return np.vstack(all_embeddings).astype(np.float32)

    def encode_passages(self, passages):
        """Generate embeddings for medical passages."""

        return self._encode(
            passages,
            is_query=False
        )

    def encode_query(self, query):
        """Generate an embedding for a user query."""

        return self._encode(
            [query],
            is_query=True
        )[0]