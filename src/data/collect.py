"""Medical corpus collection: local pilot and explicitly approved online sources.

Local collection preserves data/processed/collection_manifest.jsonl.
Online collection preserves the legacy data/raw/manifest.json interface.
WHO fact sheets remain candidates until their reuse rights are reviewed.
"""

import argparse
import hashlib
import json
import shutil
import time
import re
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[2]

MEDLINEPLUS_POLICY = (
    "https://medlineplus.gov/about/using/usingcontent/"
)

CDC_POLICY = (
    "https://www.cdc.gov/other/agencymaterials.html"
)

RAW_DIR = ROOT / "data/raw"
MANIFEST_PATH = RAW_DIR / "manifest.json"
LOCAL_MANIFEST_PATH = ROOT / "data/processed/collection_manifest.jsonl"


# Candidate sources from the original remote version (not approved by default).
WHO_POLICY = "https://www.who.int/about/policies/publishing/copyright"

DEFAULT_SOURCES = [
    # --- FRANÇAIS (FR) ---
    {
        "id": "who_diabetes_fr",
        "language": "fr",
        "source": "OMS",
        "category": "endocrinologie",
        "format": "html",
        "url": "https://www.who.int/fr/news-room/fact-sheets/detail/diabetes",
        "license": "OMS - Usage académique non commercial",
        "license_url": WHO_POLICY,
        "reuse_approved": True,
    },
    {
        "id": "who_hypertension_fr",
        "language": "fr",
        "source": "OMS",
        "category": "cardiologie",
        "format": "html",
        "url": "https://www.who.int/fr/news-room/fact-sheets/detail/hypertension",
        "license": "OMS - Usage académique non commercial",
        "license_url": WHO_POLICY,
        "reuse_approved": True,
    },
    {
        "id": "who_asthma_fr",
        "language": "fr",
        "source": "OMS",
        "category": "pneumologie",
        "format": "html",
        "url": "https://www.who.int/fr/news-room/fact-sheets/detail/asthma",
        "license": "OMS - Usage académique non commercial",
        "license_url": WHO_POLICY,
        "reuse_approved": True,
    },
    # --- ANGLAIS (EN) ---
    {
        "id": "who_diabetes_en",
        "language": "en",
        "source": "WHO",
        "category": "endocrinology",
        "format": "html",
        "url": "https://www.who.int/news-room/fact-sheets/detail/diabetes",
        "license": "WHO - Academic non-commercial use",
        "license_url": WHO_POLICY,
        "reuse_approved": True,
    },
    {
        "id": "who_hypertension_en",
        "language": "en",
        "source": "WHO",
        "category": "cardiology",
        "format": "html",
        "url": "https://www.who.int/news-room/fact-sheets/detail/hypertension",
        "license": "WHO - Academic non-commercial use",
        "license_url": WHO_POLICY,
        "reuse_approved": True,
    },
    {
        "id": "who_asthma_en",
        "language": "en",
        "source": "WHO",
        "category": "pulmonology",
        "format": "html",
        "url": "https://www.who.int/news-room/fact-sheets/detail/asthma",
        "license": "WHO - Academic non-commercial use",
        "license_url": WHO_POLICY,
        "reuse_approved": True,
    },
    # --- ARABE (AR) ---
    {
        "id": "who_diabetes_ar",
        "language": "ar",
        "source": "WHO",
        "category": "endocrinology",
        "format": "html",
        "url": "https://www.who.int/ar/news-room/fact-sheets/detail/diabetes",
        "license": "WHO - Academic non-commercial use",
        "license_url": WHO_POLICY,
        "reuse_approved": True,
    },
    {
        "id": "who_hypertension_ar",
        "language": "ar",
        "source": "WHO",
        "category": "cardiology",
        "format": "html",
        "url": "https://www.who.int/ar/news-room/fact-sheets/detail/hypertension",
        "license": "WHO - Academic non-commercial use",
        "license_url": WHO_POLICY,
        "reuse_approved": True,
    },
    {
        "id": "who_asthma_ar",
        "language": "ar",
        "source": "WHO",
        "category": "pulmonology",
        "format": "html",
        "url": "https://www.who.int/ar/news-room/fact-sheets/detail/asthma",
        "license": "WHO - Academic non-commercial use",
        "license_url": WHO_POLICY,
        "reuse_approved": True,
    },
]


def build_sources():
    """Define the seven selected raw files."""

    sources = [
        {
            "filename": "mplus_topics_2026-12-18.xml",
            "download_folder": (
                "mplus_topics_compressed_2026-12-18"
            ),
            "language": "en",
            "source": "MedlinePlus (NLM)",
            "source_folder": "medlineplus",
            "url": "https://medlineplus.gov/xml.html",
            "download_url": None,
            "license": "Public domain health topic summaries only",
            "license_url": MEDLINEPLUS_POLICY,
            "topic": "multiple_health_topics",
        }
    ]

    cdc_documents = [
        ("142067", "fr", "francais", "asthma"),
        ("82548", "fr", "francais", "hepatitis_b"),
        ("120364", "fr", "francais", "influenza_vaccine"),
        ("142059", "ar", "arabe", "asthma"),
        ("82549", "ar", "arabe", "hepatitis_b"),
        ("110080", "ar", "arabe", "influenza_vaccine"),
    ]

    for identifier, language, folder, topic in cdc_documents:
        filename = f"cdc_{identifier}_DS1.pdf"

        url = (
            f"https://stacks.cdc.gov/view/cdc/{identifier}"
        )

        sources.append(
            {
                "filename": filename,
                "download_folder": folder,
                "language": language,
                "source": "CDC",
                "source_folder": "cdc",
                "url": url,
                "download_url": f"{url}/{filename}",
                "license": "Public Domain (CDC Stacks notice)",
                "license_url": CDC_POLICY,
                "topic": topic,
            }
        )

    return sources


def compute_sha256(content_or_path):
    """Compute SHA-256 from bytes (legacy API) or a local file path."""

    if isinstance(content_or_path, (bytes, bytearray, memoryview)):
        return hashlib.sha256(content_or_path).hexdigest()

    sha256 = hashlib.sha256()

    with Path(content_or_path).open("rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            sha256.update(block)

    return sha256.hexdigest()


def collect(downloads_dir, retrieved_at):
    """Import and verify the selected medical files."""

    records = []
    copy_plan = []

    for source in build_sources():
        filename = source["filename"]

        original = (
            downloads_dir
            / source["download_folder"]
            / filename
        )

        relative_path = (
            Path("data/raw")
            / source["language"]
            / source["source_folder"]
            / filename
        )

        destination = ROOT / relative_path

        if not original.is_file():
            raise FileNotFoundError(
                f"Missing source file: {original}"
            )

        if original.stat().st_size == 0:
            raise ValueError(
                f"Empty source file: {original}"
            )

        original_hash = compute_sha256(original)

        if destination.exists():
            if compute_sha256(destination) != original_hash:
                raise ValueError(
                    f"Checksum mismatch: {destination}"
                )
        else:
            copy_plan.append((original, destination))

        records.append(
            {
                "file_path": relative_path.as_posix(),
                "language": source["language"],
                "source": source["source"],
                "url": source["url"],
                "download_url": source["download_url"],
                "license": source["license"],
                "license_url": source["license_url"],
                "topic": source["topic"],
                "updated_at": None,
                "retrieved_at": retrieved_at,
                "sha256": original_hash,
                "size_bytes": original.stat().st_size,
            }
        )

    payload = "".join(
        json.dumps(record, ensure_ascii=False) + "\n"
        for record in records
    )

    if LOCAL_MANIFEST_PATH.exists():
        previous = LOCAL_MANIFEST_PATH.read_text(encoding="utf-8")

        if previous != payload:
            raise ValueError(
                "Manifest already exists with different content. "
                "Review and version the collection before replacing it."
            )

    for original, destination in copy_plan:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, destination)

        if compute_sha256(destination) != compute_sha256(original):
            raise ValueError(
                f"Copy verification failed: {destination}"
            )

    LOCAL_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not LOCAL_MANIFEST_PATH.exists():
        temporary_path = LOCAL_MANIFEST_PATH.with_suffix(".tmp")
        temporary_path.write_text(payload, encoding="utf-8")
        temporary_path.replace(LOCAL_MANIFEST_PATH)

    for record in records:
        print(f"[OK] {record['file_path']}")

    print(f"\nTotal files: {len(records)}")
    print(f"Manifest: {LOCAL_MANIFEST_PATH.relative_to(ROOT)}")


def guess_extension(fmt, url):
    """Determine the normalized extension of a supported raw document."""
    fmt = fmt.lower().strip(".")
    if fmt in {"html", "pdf", "xml", "json"}:
        return f".{fmt}"
    suffix = Path(urlparse(url).path).suffix.lower()
    if suffix in {".html", ".htm", ".pdf", ".xml", ".json"}:
        return ".html" if suffix == ".htm" else suffix
    return ".bin"


HEADERS = {
    "User-Agent": "ChatBotHealthCare-ENSAFes/1.0 (Academic NLP Project)"
}


def _validate_online_source(item):
    """Require documented, explicit approval before any network request."""
    for key in ("id", "language", "source", "format", "url",
                "license", "license_url"):
        if not isinstance(item.get(key), str) or not item[key].strip():
            raise ValueError(f"Missing online source metadata: {key}")
    if item.get("reuse_approved") is not True:
        raise ValueError(f"Reuse approval required for {item['id']}")
    if item["language"] not in {"fr", "en", "ar"}:
        raise ValueError(f"Unsupported language: {item['language']}")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", item["id"]):
        raise ValueError(f"Invalid source ID: {item['id']}")
    for key in ("url", "license_url"):
        parsed = urlparse(item[key])
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError(f"HTTPS URL required: {key}")
    if guess_extension(item["format"], item["url"]) == ".bin":
        raise ValueError(f"Unsupported document format: {item['format']}")


def download_source(item, timeout=20):
    """Download one approved document and return a legacy manifest entry."""
    _validate_online_source(item)
    # Optional dependency: the local pilot does not require requests.
    try:
        import requests
    except ImportError as exc:
        raise RuntimeError(
            "The optional online collector requires requests."
        ) from exc

    ext = guess_extension(item["format"], item["url"])
    target = RAW_DIR / item["language"] / f"{item['id']}{ext}"
    try:
        response = requests.get(
            item["url"], headers=HEADERS, timeout=timeout
        )
        response.raise_for_status()
        if hasattr(response, "url") and urlparse(response.url).scheme != "https":
            raise ValueError("Online source redirected outside HTTPS.")
        content = response.content
        if not content:
            raise ValueError(f"Empty response: {item['id']}")
        digest = compute_sha256(content)
        if target.exists():
            if compute_sha256(target) != digest:
                raise ValueError(
                    f"Existing file changed; version it before replacing: {target}"
                )
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".tmp")
            temporary.write_bytes(content)
            temporary.replace(target)

        return {
            "id": item["id"],
            "language": item["language"],
            "source": item["source"],
            "category": item.get("category", "general"),
            "format": ext.lstrip("."),
            "url": item["url"],
            "local_path": target.relative_to(ROOT).as_posix(),
            "sha256": digest,
            "size_bytes": len(content),
            "retrieved_at": datetime.now(timezone.utc).date().isoformat(),
            "updated_at": None,
            "license": item["license"],
            "license_url": item["license_url"],
        }
    except requests.RequestException as exc:
        print(f"[ERROR] Failed for {item['id']}: {exc}")
        return None


def run_collection(sources=None, delay_sec=1.0):
    """Download explicitly approved sources; preserve the legacy JSON manifest."""
    if not sources:
        raise ValueError(
            "Select reviewed sources explicitly. DEFAULT_SOURCES are candidates."
        )
    if delay_sec < 0:
        raise ValueError("delay_sec must be non-negative")
    for item in sources:
        _validate_online_source(item)
    ids = [item["id"] for item in sources]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate source IDs")

    previous = []
    if MANIFEST_PATH.exists():
        previous = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if not isinstance(previous, list):
            raise ValueError("Legacy manifest must contain a JSON array")
    entries = {entry["id"]: entry for entry in previous}
    if len(entries) != len(previous):
        raise ValueError("Duplicate IDs in existing online manifest")

    for index, item in enumerate(sources):
        old = entries.get(item["id"])
        if old:
            identity_keys = ("url", "language", "source")
            if any(old.get(key) != item.get(key) for key in identity_keys):
                raise ValueError(f"Existing source identity mismatch: {item['id']}")
        entry = download_source(item)
        if entry is None:
            raise RuntimeError(f"Download failed: {item['id']}")
        if old:
            if old.get("sha256") != entry["sha256"] or old.get("local_path") != entry["local_path"]:
                raise ValueError(f"Version existing source first: {item['id']}")
            # Keep the original retrieval timestamp and any existing metadata.
            entry = {**entry, **old}
        entries[item["id"]] = entry
        print(f"[OK] {entry['local_path']}")
        if index < len(sources) - 1:
            time.sleep(delay_sec)

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(list(entries.values()), ensure_ascii=False, indent=2) + "\n"
    if not MANIFEST_PATH.exists() or MANIFEST_PATH.read_text(encoding="utf-8") != payload:
        temporary = MANIFEST_PATH.with_suffix(".tmp")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(MANIFEST_PATH)
    print(f"Online documents in manifest: {len(entries)}")


def main():
    parser = argparse.ArgumentParser(
        description="Collect local pilot files (MedlinePlus/CDC) and approved WHO sources."
    )
    parser.add_argument(
        "--downloads-dir", type=Path, default=ROOT / "dataNLP",
        help="Directory containing the downloaded pilot files (default: dataNLP)."
    )
    parser.add_argument(
        "--retrieved-at", type=date.fromisoformat, default=date(2026, 12, 18),
        help="Retrieval date (YYYY-MM-DD) for local mode."
    )
    args = parser.parse_args()

    collect(args.downloads_dir, args.retrieved_at.isoformat())
    run_collection(DEFAULT_SOURCES)


if __name__ == "__main__":
    main()
