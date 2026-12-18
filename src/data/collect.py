"""
Step 2: Reproducible document collection for ChatBotHealthCare (S1).
Supports HTML, PDF, XML, JSON.
Saves raw files to data/raw/<lang>/ and provenance metadata to data/raw/manifest.json.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List
from urllib.parse import urlparse

import requests

RAW_DIR = Path("data/raw")
MANIFEST_PATH = RAW_DIR / "manifest.json"

HEADERS = {
    "User-Agent": "ChatBotHealthCare-ENSAFes/1.0 (Academic NLP Project; respectful crawler)"
}

# Initial multilingual mini-corpus (WHO fact sheets: same diseases in FR, EN, AR)
DEFAULT_SOURCES: List[Dict[str, str]] = [
    # --- FRANÇAIS (FR) ---
    {
        "id": "who_diabetes_fr",
        "language": "fr",
        "source": "OMS",
        "category": "endocrinologie",
        "format": "html",
        "url": "https://www.who.int/fr/news-room/fact-sheets/detail/diabetes",
    },
    {
        "id": "who_hypertension_fr",
        "language": "fr",
        "source": "OMS",
        "category": "cardiologie",
        "format": "html",
        "url": "https://www.who.int/fr/news-room/fact-sheets/detail/hypertension",
    },
    {
        "id": "who_asthma_fr",
        "language": "fr",
        "source": "OMS",
        "category": "pneumologie",
        "format": "html",
        "url": "https://www.who.int/fr/news-room/fact-sheets/detail/asthma",
    },
    # --- ANGLAIS (EN) ---
    {
        "id": "who_diabetes_en",
        "language": "en",
        "source": "WHO",
        "category": "endocrinology",
        "format": "html",
        "url": "https://www.who.int/news-room/fact-sheets/detail/diabetes",
    },
    {
        "id": "who_hypertension_en",
        "language": "en",
        "source": "WHO",
        "category": "cardiology",
        "format": "html",
        "url": "https://www.who.int/news-room/fact-sheets/detail/hypertension",
    },
    {
        "id": "who_asthma_en",
        "language": "en",
        "source": "WHO",
        "category": "pulmonology",
        "format": "html",
        "url": "https://www.who.int/news-room/fact-sheets/detail/asthma",
    },
    # --- ARABE (AR) ---
    {
        "id": "who_diabetes_ar",
        "language": "ar",
        "source": "WHO",
        "category": "endocrinology",
        "format": "html",
        "url": "https://www.who.int/ar/news-room/fact-sheets/detail/diabetes",
    },
    {
        "id": "who_hypertension_ar",
        "language": "ar",
        "source": "WHO",
        "category": "cardiology",
        "format": "html",
        "url": "https://www.who.int/ar/news-room/fact-sheets/detail/hypertension",
    },
    {
        "id": "who_asthma_ar",
        "language": "ar",
        "source": "WHO",
        "category": "pulmonology",
        "format": "html",
        "url": "https://www.who.int/ar/news-room/fact-sheets/detail/asthma",
    },
]


def compute_sha256(content: bytes) -> str:
    """Compute SHA-256 digest of raw file bytes."""
    return hashlib.sha256(content).hexdigest()


def guess_extension(fmt: str, url: str) -> str:
    """Determine normalized file extension."""
    fmt = fmt.lower().strip(".")
    if fmt in {"html", "pdf", "xml", "json"}:
        return f".{fmt}"
    path_suffix = Path(urlparse(url).path).suffix.lower()
    if path_suffix in {".html", ".htm", ".pdf", ".xml", ".json"}:
        return ".html" if path_suffix == ".htm" else path_suffix
    return ".bin"


def download_source(item: Dict[str, str], timeout: int = 20) -> Dict[str, str | int | None] | None:
    """Download one document and return its manifest entry."""
    lang = item["language"]
    ext = guess_extension(item["format"], item["url"])
    target_dir = RAW_DIR / lang
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / f"{item['id']}{ext}"

    try:
        response = requests.get(item["url"], headers=HEADERS, timeout=timeout)
        response.raise_for_status()
        content = response.content
        output_path.write_bytes(content)

        return {
            "id": item["id"],
            "language": lang,
            "source": item["source"],
            "category": item.get("category", "general"),
            "format": ext.lstrip("."),
            "url": item["url"],
            "local_path": output_path.as_posix(),
            "sha256": compute_sha256(content),
            "size_bytes": len(content),
            "retrieved_at": datetime.now(timezone.utc).date().isoformat(),
            "updated_at": None,
        }
    except requests.RequestException as exc:
        print(f"[ERROR] Failed for {item['id']} ({item['url']}): {exc}")
        return None


def run_collection(sources: List[Dict[str, str]] = DEFAULT_SOURCES, delay_sec: float = 1.0) -> None:
    """Download all configured sources and write data/raw/manifest.json."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest_entries: List[Dict[str, str | int | None]] = []

    print(f"Starting collection of {len(sources)} documents...")
    for idx, item in enumerate(sources, start=1):
        print(f"[{idx}/{len(sources)}] Downloading {item['id']} ({item['language']})")
        entry = download_source(item)
        if entry:
            manifest_entries.append(entry)
            print(f"   -> OK ({entry['size_bytes']} bytes): {entry['local_path']}")
        if idx < len(sources):
            time.sleep(delay_sec)

    MANIFEST_PATH.write_text(
        json.dumps(manifest_entries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nDone: {len(manifest_entries)}/{len(sources)} documents saved.")
    print(f"Manifest: {MANIFEST_PATH.as_posix()}")


if __name__ == "__main__":
    run_collection()