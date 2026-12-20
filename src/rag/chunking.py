import json
import re
import hashlib

from bisect import bisect_right
from functools import lru_cache
from pathlib import Path
from transformers import AutoTokenizer


MODEL_CONFIGS = {
    "intfloat/multilingual-e5-small": {
        "max_length": 512,
        "prefix": "passage: ",
    },
    "BAAI/bge-m3": {
        "max_length": 8192,
        "prefix": "",
    },
}

DEFAULT_MODEL = "intfloat/multilingual-e5-small"


@lru_cache(maxsize=2)
def get_tokenizer(model_name):
    return AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True
    )


def load_corpus(path):
    """Load a JSONL medical corpus."""

    with Path(path).open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def chunk_document(
    document,
    model_name=DEFAULT_MODEL,
    chunk_size=400,
    overlap=40,
    strategy="fixed"
):
    """Split a medical document into overlapping chunks."""

    if strategy not in {"fixed", "paragraph"}:
        raise ValueError("Unsupported chunking strategy")

    tokenizer = get_tokenizer(model_name)

    config = MODEL_CONFIGS[model_name]
    prefix = config["prefix"]

    max_length = min(
        chunk_size,
        config["max_length"],
        tokenizer.model_max_length
    )

    reserved_tokens = len(
        tokenizer.encode(prefix, add_special_tokens=True)
    )

    budget = max_length - reserved_tokens

    if not 0 <= overlap < budget:
        raise ValueError("Invalid chunk size or overlap")

    text = document["content"].strip()

    if not text:
        return []

    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False
    )

    offsets = encoded["offset_mapping"]
    total_tokens = len(offsets)

    # Identify paragraph boundaries
    paragraph_ends = []

    if strategy == "paragraph":
        token_ends = [end for _, end in offsets]

        paragraph_ends = [
            bisect_right(token_ends, match.start())
            for match in re.finditer(r"\n\s*\n", text)
        ]

    config_id = hashlib.sha256(
        f"{model_name}|{chunk_size}|{overlap}|{strategy}|{text}"
        .encode("utf-8")
    ).hexdigest()[:16]

    chunks = []
    start = 0

    while start < total_tokens:

        end = min(start + budget, total_tokens)

        # Prefer paragraph boundaries when possible
        if strategy == "paragraph" and end < total_tokens:
            candidates = [
                boundary
                for boundary in paragraph_ends
                if start + max(overlap, budget // 2)
                < boundary <= end
            ]

            if candidates:
                end = candidates[-1]

        # Respect the actual embedding input limit
        while end > start:

            passage = text[
                offsets[start][0]:offsets[end - 1][1]
            ].strip()

            token_count = len(
                tokenizer.encode(
                    prefix + passage,
                    add_special_tokens=True,
                    truncation=False
                )
            )

            if token_count <= max_length:
                break

            end -= 1

        if end <= start:
            raise ValueError("Unable to create a valid chunk")

        if passage:

            chunk_index = len(chunks)

            chunks.append({
                **document,
                "chunk_id": (
                    f"{document['doc_id']}_"
                    f"{config_id}_{chunk_index}"
                ),
                "chunk_index": chunk_index,
                "content": passage,
                "token_count": token_count,
            })

        if end >= total_tokens:
            break

        start = max(start + 1, end - overlap)

    return chunks


def chunk_corpus(
    documents,
    model_name=DEFAULT_MODEL,
    chunk_size=400,
    overlap=40,
    strategy="fixed"
):
    """Split the entire medical corpus."""

    chunks = []

    for document in documents:

        chunks.extend(
            chunk_document(
                document=document,
                model_name=model_name,
                chunk_size=chunk_size,
                overlap=overlap,
                strategy=strategy
            )
        )

    return chunks