"""User-uploaded knowledge documents for in-app RAG (no auto-generated policy LLM)."""
from __future__ import annotations

import io
import re
from typing import Any, Dict, List, Optional

MAX_RAG_CHARS = 120_000
_CHUNK_SIZE = 2_400


def chunk_text(text: str, *, max_chars: int = _CHUNK_SIZE) -> List[str]:
    raw = (text or "").strip()
    if not raw:
        return []
    parts = [p.strip() for p in re.split(r"\n{2,}", raw) if p.strip()]
    chunks: List[str] = []
    buf = ""
    for part in parts:
        if len(buf) + len(part) + 2 <= max_chars:
            buf = f"{buf}\n\n{part}".strip() if buf else part
            continue
        if buf:
            chunks.append(buf)
        if len(part) <= max_chars:
            buf = part
        else:
            for i in range(0, len(part), max_chars):
                chunks.append(part[i : i + max_chars])
            buf = ""
    if buf:
        chunks.append(buf)
    return chunks


def parse_rag_document_bytes(filename: str, raw: bytes) -> Dict[str, Any]:
    """Extract plain text from PDF, Word, or text/markdown uploads."""
    name = (filename or "document.txt").lower()
    text = ""

    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw))
        parts = []
        for page in reader.pages:
            part = page.extract_text() or ""
            if part.strip():
                parts.append(part)
        text = "\n".join(parts)
    elif name.endswith(".docx"):
        from docx import Document

        doc = Document(io.BytesIO(raw))
        text = "\n".join(p.text for p in doc.paragraphs if (p.text or "").strip())
    else:
        text = raw.decode("utf-8-sig", errors="replace")

    text = (text or "").strip()
    if not text:
        raise ValueError("That file has no readable text.")
    if len(text) > MAX_RAG_CHARS:
        text = text[:MAX_RAG_CHARS] + "\n…(truncated)"

    chunks = chunk_text(text)
    return {
        "filename": filename or "document.txt",
        "text": text,
        "chunks": chunks,
    }


def rag_documents_from_upload(upload: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(upload, dict) or not str(upload.get("text") or "").strip():
        return []
    text = str(upload["text"]).strip()
    chunks = upload.get("chunks") if isinstance(upload.get("chunks"), list) else chunk_text(text)
    return [
        {
            "filename": str(upload.get("filename") or "document.txt"),
            "text": text,
            "chunks": [str(c) for c in chunks if str(c).strip()],
        }
    ]


def apply_rag_upload_to_definition(
    defn: Dict[str, Any],
    upload: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    if not upload or not str(upload.get("text") or "").strip():
        return defn
    out = dict(defn)
    meta = dict(out.get("meta") or {})
    meta["ragDocuments"] = rag_documents_from_upload(upload)
    meta["ragSource"] = "upload"
    out["meta"] = meta
    return out


def uploaded_rag_chunks(defn: Dict[str, Any]) -> List[tuple[str, str]]:
    meta = defn.get("meta") if isinstance(defn.get("meta"), dict) else {}
    docs = meta.get("ragDocuments") if isinstance(meta.get("ragDocuments"), list) else []
    chunks: List[tuple[str, str]] = []
    for i, doc in enumerate(docs):
        if not isinstance(doc, dict):
            continue
        fname = str(doc.get("filename") or f"document_{i + 1}")
        parts = doc.get("chunks") if isinstance(doc.get("chunks"), list) else []
        if not parts and doc.get("text"):
            parts = chunk_text(str(doc.get("text")))
        for j, text in enumerate(parts):
            body = str(text or "").strip()
            if not body:
                continue
            chunks.append((f"rag:{i}:{j}", f"Uploaded knowledge — {fname}:\n{body}"))
    return chunks


def has_uploaded_rag(defn: Dict[str, Any]) -> bool:
    return bool(uploaded_rag_chunks(defn))