"""
Step 3: Text and metadata extraction for ChatBotHealthCare (S1).
Reads data/raw/manifest.json, extracts text from HTML, PDF, XML, or JSON files,
and writes intermediate records to data/processed/extracted_documents.jsonl.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional

from bs4 import BeautifulSoup

MANIFEST_PATH = Path("data/raw/manifest.json")
OUTPUT_PATH = Path("data/processed/extracted_documents.jsonl")


def extract_date_from_text_or_meta(soup: BeautifulSoup) -> Optional[str]:
    """Try to extract an ISO date (YYYY-MM-DD) from HTML meta tags. Returns None if unavailable."""
    meta_selectors = [
        ("meta", {"property": "article:modified_time"}),
        ("meta", {"name": "last-modified"}),
        ("meta", {"name": "date"}),
        ("meta", {"name": "dcterms.modified"}),
        ("meta", {"name": "DC.date.issued"}),
    ]
    for tag, attrs in meta_selectors:
        el = soup.find(tag, attrs=attrs)
        if el and el.get("content"):
            match = re.search(r"\d{4}-\d{2}-\d{2}", el["content"])
            if match:
                return match.group(0)
    return None


def extract_html(path: Path) -> tuple[str, str, Optional[str]]:
    """Extract title, main text, and optional update date from an HTML file."""
    raw_html = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw_html, "html.parser")

    updated_at = extract_date_from_text_or_meta(soup)

    # Extract title
    title = ""
    h1 = soup.find("h1")
    if h1:
        title = h1.get_text(" ", strip=True)
    elif soup.title and soup.title.string:
        title = soup.title.string.strip()

    # Remove non-content elements
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript", "form"]):
        tag.decompose()

    # Prefer <main> or <article> when available (WHO fact sheets use main content containers)
    container = soup.find("article") or soup.find("main") or soup.body or soup
    lines: List[str] = []
    for elem in container.find_all(["h1", "h2", "h3", "p", "li"]):
        txt = elem.get_text(" ", strip=True)
        if txt:
            lines.append(txt)

    content = "\n".join(lines)
    return title, content, updated_at


def extract_pdf(path: Path) -> tuple[str, str, Optional[str]]:
    """Extract title and text from a PDF file using PyMuPDF (fitz)."""
    import fitz  # Imported lazily so HTML-only runs don't fail if PyMuPDF isn't installed yet

    with fitz.open(path) as doc:
        meta = doc.metadata or {}
        title = (meta.get("title") or path.stem).strip()
        updated_at = None
        mod_date = meta.get("modDate") or ""
        match = re.search(r"(\d{4})(\d{2})(\d{2})", mod_date)
        if match:
            updated_at = f"{match.group(1)}-{match.group(2)}-{match.group(3)}"

        pages = [page.get_text("text") for page in doc]
    return title, "\n".join(pages), updated_at


def extract_xml(path: Path) -> tuple[str, str, Optional[str]]:
    """Extract text from an XML file."""
    tree = ET.parse(path)
    root = tree.getroot()
    title = path.stem
    texts = [t.strip() for t in root.itertext() if t and t.strip()]
    return title, "\n".join(texts), None


def extract_json(path: Path) -> tuple[str, str, Optional[str]]:
    """Extract text from a JSON file."""
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    title = str(data.get("title", path.stem)) if isinstance(data, dict) else path.stem
    updated_at = data.get("updated_at") if isinstance(data, dict) else None
    content = json.dumps(data, ensure_ascii=False, indent=2)
    return title, content, updated_at


def extract_document(entry: Dict[str, object]) -> Optional[Dict[str, object]]:
    """Dispatch extraction by file format and build a normalized record."""
    local_path = Path(str(entry["local_path"]))
    if not local_path.exists():
        print(f"[WARN] Missing file: {local_path}")
        return None

    fmt = str(entry.get("format", local_path.suffix.lstrip("."))).lower()
    if fmt == "html":
        title, content, updated_at = extract_html(local_path)
    elif fmt == "pdf":
        title, content, updated_at = extract_pdf(local_path)
    elif fmt == "xml":
        title, content, updated_at = extract_xml(local_path)
    elif fmt == "json":
        title, content, updated_at = extract_json(local_path)
    else:
        print(f"[WARN] Unsupported format '{fmt}' for {local_path}")
        return None

    return {
        "doc_id": str(entry["id"]),
        "title": title or str(entry["id"]),
        "language": str(entry["language"]),
        "content": content,
        "source": str(entry["source"]),
        "url": str(entry["url"]),
        "category": str(entry.get("category", "general")),
        "updated_at": updated_at,
        "retrieved_at": str(entry["retrieved_at"]),
    }


def run_extraction() -> None:
    """Read manifest.json and write extracted_documents.jsonl."""
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}. Run collect.py first.")

    entries = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    extracted: List[Dict[str, object]] = []
    for entry in entries:
        record = extract_document(entry)
        if record:
            extracted.append(record)
            print(f"[OK] {record['doc_id']} ({record['language']}) - {len(str(record['content']))} chars")

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for rec in extracted:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\nDone: {len(extracted)}/{len(entries)} documents extracted -> {OUTPUT_PATH.as_posix()}")


if __name__ == "__main__":
    run_extraction()