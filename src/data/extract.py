"""Extract traceable medical documents from local and online manifests.

MedlinePlus Health Topics: one English document per health topic, using only
the full-summary field. The local pilot and the online manifest are supported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "data/raw/manifest.json"  # Legacy online manifest.
LOCAL_MANIFEST_PATH = ROOT / "data/processed/collection_manifest.jsonl"
OUTPUT_PATH = ROOT / "data/processed/extracted_documents.jsonl"

LANGUAGES = {"fr", "en", "ar"}
TOPIC_CATEGORIES = {
    "asthma": "pulmonology",
    "hepatitis_b": "infectious_diseases",
    "influenza_vaccine": "vaccination",
    "multiple_health_topics": "general",
}
# These CDC brochures have the English translation on the reverse page.
BILINGUAL_CDC_FILES = {"cdc_82548_DS1.pdf", "cdc_82549_DS1.pdf"}


def _iso_date(value):
    """Do not invent dates or interpret PDF modification dates as review dates."""
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return None
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError:
        return None


def extract_date_from_text_or_meta(soup):
    """Extract an explicitly declared HTML update date, if available."""
    selectors = (
        ("property", "article:modified_time"),
        ("name", "last-modified"),
        ("name", "dcterms.modified"),
    )
    for attr, value in selectors:
        element = soup.find("meta", attrs={attr: value})
        if element and element.get("content"):
            match = re.search(r"\d{4}-\d{2}-\d{2}", element["content"])
            if match:
                result = _iso_date(match.group(0))
                if result:
                    return result
    return None


def extract_html(path: Path):
    """Extract title, main text and optional update date from an HTML file."""
    from bs4 import BeautifulSoup  # Optional for XML/PDF-only extraction.

    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    updated_at = extract_date_from_text_or_meta(soup)
    heading = soup.find("h1")
    title = (
        heading.get_text(" ", strip=True) if heading
        else (soup.title.get_text(" ", strip=True) if soup.title else "")
    )
    for tag in soup(["script", "style", "nav", "header", "footer", "aside",
                     "noscript", "form"]):
        tag.decompose()
    container = soup.find("article") or soup.find("main") or soup.body or soup
    lines = []
    for element in container.find_all(["h1", "h2", "h3", "p", "li"]):
        # Avoid extracting an entire parent list item and its paragraphs twice.
        if element.find(["h1", "h2", "h3", "p", "li"]):
            continue
        value = element.get_text(" ", strip=True)
        if value:
            lines.append(value)
    content = "\n".join(lines) or container.get_text("\n", strip=True)
    return title, content, updated_at


def extract_pdf(path: Path):
    """Extract PDF text; leave language/OCR review to the data team."""
    import fitz

    with fitz.open(path) as document:
        metadata = document.metadata or {}
        title = (metadata.get("title") or path.stem).strip()
        # CDC 82548 and 82549 are bilingual with their English translation
        # on the reverse. Do not ingest the English reverse as French/Arabic.
        page_numbers = [0] if path.name in BILINGUAL_CDC_FILES else range(len(document))
        pages = [document[index].get_text("text") for index in page_numbers]
    return title, "\n".join(pages).strip(), None


def extract_xml(path: Path):
    """Legacy generic XML extractor (not used for MedlinePlus Health Topics)."""
    root = ET.parse(path).getroot()
    values = [text.strip() for text in root.itertext() if text and text.strip()]
    return path.stem, "\n".join(values), None


def extract_json(path: Path):
    """Legacy generic JSON extraction."""
    data = json.loads(path.read_text(encoding="utf-8"))
    title = str(data.get("title", path.stem)) if isinstance(data, dict) else path.stem
    updated_at = _iso_date(data.get("updated_at")) if isinstance(data, dict) else None
    return title, json.dumps(data, ensure_ascii=False, indent=2), updated_at


class _SummaryTextParser(HTMLParser):
    """Convert summary HTML to text while preserving medical text and sections."""

    BLOCKS = {"p", "div", "section", "h1", "h2", "h3", "h4", "h5", "h6",
              "li", "ul", "ol", "br", "tr", "table", "blockquote"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript"}:
            self.hidden_depth += 1
        elif not self.hidden_depth and tag in self.BLOCKS:
            self.parts.append("\n")
        elif not self.hidden_depth and tag in {"td", "th"}:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript"} and self.hidden_depth:
            self.hidden_depth -= 1
        elif not self.hidden_depth and tag in self.BLOCKS | {"td", "th"}:
            self.parts.append("\n" if tag in self.BLOCKS else " ")

    def handle_data(self, data):
        if not self.hidden_depth:
            self.parts.append(data)

    def text(self):
        lines = "".join(self.parts).splitlines()
        return "\n".join(
            normalized for line in lines
            if (normalized := " ".join(line.split()))
        ).strip()


def _summary_text(summary):
    """Accept escaped HTML or real child elements inside full-summary."""
    markup = summary.text or ""
    markup += "".join(ET.tostring(child, encoding="unicode") for child in summary)
    parser = _SummaryTextParser()
    parser.feed(markup)
    parser.close()
    return parser.text()


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_path(path):
    path = Path(path)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _normalize_entry(entry):
    """Adapt both manifest schemas to a shared internal representation."""
    if not isinstance(entry, dict):
        raise ValueError("Manifest entry must be an object")
    file_path = entry.get("file_path") or entry.get("local_path")
    if not isinstance(file_path, str) or not file_path:
        raise ValueError("Missing file_path/local_path")
    path = _resolve_path(file_path)
    if not path.is_relative_to((ROOT / "data/raw").resolve()):
        raise ValueError(f"Raw file path must stay inside data/raw: {file_path}")
    language = entry.get("language")
    if language not in LANGUAGES:
        raise ValueError(f"Unsupported language: {language}")
    for field in ("source", "url", "license", "license_url", "retrieved_at"):
        if not isinstance(entry.get(field), str) or not entry[field].strip():
            raise ValueError(f"Missing provenance field {field}: {file_path}")
    if urlparse(entry["url"]).scheme != "https" or urlparse(entry["license_url"]).scheme != "https":
        raise ValueError(f"HTTPS source and reuse policy required: {file_path}")
    if not _iso_date(entry["retrieved_at"]):
        raise ValueError(f"Invalid retrieval date: {file_path}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing raw file: {path}")
    expected = entry.get("sha256")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        raise ValueError(f"Missing/invalid SHA-256: {file_path}")
    if _sha256(path) != expected.lower():
        raise ValueError(f"SHA-256 mismatch: {file_path}")
    if "size_bytes" in entry and entry["size_bytes"] != path.stat().st_size:
        raise ValueError(f"File size mismatch: {file_path}")

    fmt = str(entry.get("format") or path.suffix.lstrip(".")).lower()
    if fmt not in {"html", "pdf", "xml", "json"}:
        raise ValueError(f"Unsupported format: {fmt}")
    identifier = entry.get("id")
    if not identifier:
        match = re.fullmatch(r"cdc_(\d+)_DS1\.pdf", path.name)
        if match:
            identifier = f"cdc_{match.group(1)}"
        else:
            digest = hashlib.sha256(
                f"{entry['source']}|{language}|{entry['url']}".encode("utf-8")
            ).hexdigest()[:24]
            identifier = f"source_{digest}"
    if not isinstance(identifier, str) or not identifier.strip():
        raise ValueError(f"Invalid source ID: {file_path}")
    return {
        **entry,
        "id": identifier,
        "local_path": path,
        "format": fmt,
        "category": entry.get("category") or TOPIC_CATEGORIES.get(entry.get("topic"), "general"),
    }


def _record(entry, title, content, updated_at=None, **overrides):
    record = {
        "doc_id": entry["id"],
        "title": title or entry["id"],
        "language": entry["language"],
        "content": content,
        "source": entry["source"],
        "url": entry["url"],
        "category": entry["category"],
        "updated_at": _iso_date(entry.get("updated_at")) or _iso_date(updated_at),
        "retrieved_at": entry["retrieved_at"],
        **overrides,
    }
    if not isinstance(record["content"], str) or not record["content"].strip():
        raise ValueError(f"No extractable text: {record['doc_id']}")
    return record


def _is_medlineplus(entry):
    return entry["format"] == "xml" and (
        "medlineplus" in entry["source"].lower()
        or urlparse(entry["url"]).hostname in {"medlineplus.gov", "www.medlineplus.gov"}
    )


def _extract_medlineplus(entry):
    """Return one record per English topic; exclude every non-summary field."""
    root = ET.parse(entry["local_path"]).getroot()
    if root.tag != "health-topics":
        raise ValueError("Expected MedlinePlus health-topics XML")
    records = []
    for topic in root.findall("health-topic"):
        if topic.get("language") != "English":
            continue
        identifier = topic.get("id", "").strip()
        title = topic.get("title", "").strip()
        url = topic.get("url", "").strip()
        summary = topic.find("full-summary")
        if not identifier or not title or urlparse(url).scheme != "https" or summary is None:
            raise ValueError(f"Incomplete English MedlinePlus topic: {identifier or 'unknown'}")
        if urlparse(url).hostname not in {"medlineplus.gov", "www.medlineplus.gov"}:
            raise ValueError(f"Unexpected MedlinePlus topic URL: {url}")
        groups = [
            group.text.strip() for group in topic.findall("group")
            if group.text and group.text.strip()
        ]
        records.append(_record(
            entry,
            title,
            _summary_text(summary),
            doc_id=f"medlineplus_{identifier}",
            language="en",
            url=url,
            category=groups[0] if groups else "general",
            updated_at=None,  # XML date-created is not the review date.
        ))
    if not records:
        raise ValueError("No English MedlinePlus health topics extracted")
    return records


def _extract_single(entry):
    extractors = {"html": extract_html, "pdf": extract_pdf,
                  "xml": extract_xml, "json": extract_json}
    title, content, updated_at = extractors[entry["format"]](entry["local_path"])
    if entry["format"] == "pdf" and entry["language"] == "ar":
        # Detect clearly unusable extraction, not linguistic correctness.
        if not re.search(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]", content):
            raise ValueError(f"No Arabic characters extracted: {entry['id']} (manual/OCR review required)")
    return _record(entry, title, content, updated_at)


def extract_document(entry):
    """Legacy single-document API; MedlinePlus is deliberately multi-record."""
    normalized = _normalize_entry(entry)
    if _is_medlineplus(normalized):
        raise ValueError("Use run_extraction for multi-topic MedlinePlus XML")
    return _extract_single(normalized)


def _load_manifest(path):
    path = _resolve_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    if path.suffix.lower() == ".jsonl":
        entries = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    else:
        entries = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Manifest must contain file entries: {path}")
    return entries


def run_extraction(manifest_paths=None, output_path=None, replace=False):
    """Extract one or more manifests, then atomically write the intermediate JSONL."""
    if manifest_paths is None:
        manifest_paths = [LOCAL_MANIFEST_PATH if LOCAL_MANIFEST_PATH.is_file() else MANIFEST_PATH]
    elif isinstance(manifest_paths, (str, Path)):
        manifest_paths = [manifest_paths]
    output = _resolve_path(output_path or OUTPUT_PATH)

    entries = []
    seen_paths = set()
    for manifest in manifest_paths:
        for raw_entry in _load_manifest(manifest):
            entry = _normalize_entry(raw_entry)
            if entry["local_path"] in seen_paths:
                raise ValueError(f"File listed twice: {entry['local_path']}")
            seen_paths.add(entry["local_path"])
            entries.append(entry)

    records = []
    ids = set()
    for entry in entries:
        extracted = _extract_medlineplus(entry) if _is_medlineplus(entry) else [_extract_single(entry)]
        for record in extracted:
            if record["doc_id"] in ids:
                raise ValueError(f"Duplicate document ID: {record['doc_id']}")
            ids.add(record["doc_id"])
            records.append(record)
        print(f"[OK] {entry['id']} ({entry['language']}) -> {len(extracted)} document(s)")

    payload = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    if output.is_file():
        if output.read_text(encoding="utf-8") == payload:
            print("Output unchanged.")
            return records
        if not replace:
            raise ValueError(f"Output already differs: {output}. Review and use --replace only for an intentional update.")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(output)

    counts = {language: sum(record["language"] == language for record in records) for language in sorted(LANGUAGES)}
    print(f"Done: {len(records)} documents from {len(entries)} raw files.")
    print(f"By language: {counts}")
    print(f"Output: {output}")
    return records


def main():
    parser = argparse.ArgumentParser(description="Extract medical documents from verified manifests.")
    parser.add_argument("--manifest", type=Path, action="append",
                        help="JSON or JSONL manifest; repeat to combine approved collections.")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--replace", action="store_true",
                        help="Allow intentional replacement of a changed intermediate output.")
    args = parser.parse_args()
    run_extraction(args.manifest, args.output, args.replace)


if __name__ == "__main__":
    main()
