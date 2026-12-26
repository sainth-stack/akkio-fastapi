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
            **({"generated": True} if upload.get("generated") else {}),
        }
    ]


def _rag_entry_rows(text: str) -> List[Dict[str, Any]]:
    """Turn uploaded knowledge into id, problem, and solution rows."""
    parts = re.split(r"(?=(?:Vendor ID|Ticket ID|ID)\s*:)", text or "", flags=re.I)
    rows: List[Dict[str, Any]] = []
    for part in parts:
        body = part.strip()
        if not body:
            continue
        id_match = re.search(r"(?:Vendor ID|Ticket ID|ID)\s*:\s*(\S+)", body, re.I)
        if not id_match:
            continue
        problem = ""
        problem_match = re.search(
            r"(?:Description\s*\(problem statement\)|Problem|Description)\s*:\s*(.+)",
            body,
            re.I,
        )
        if problem_match:
            problem = problem_match.group(1).strip()
        solution = ""
        solution_match = re.search(r"Solution\s*:\s*([\s\S]+)", body, re.I)
        if solution_match:
            solution = re.sub(r"\n-{3,}\s*$", "", solution_match.group(1)).strip()
        rows.append(
            {
                "record_id": id_match.group(1).strip(),
                "problem": problem or body[:240],
                "solution": solution or body,
            }
        )
    if rows:
        return rows
    return [
        {"record_id": f"chunk_{i + 1}", "problem": chunk[:240], "solution": chunk}
        for i, chunk in enumerate(chunk_text(text))
    ]


def _fill_rag_pages(
    defn: Dict[str, Any],
    rows: List[Dict[str, Any]],
    *,
    title: str = "Uploaded knowledge",
    headers: tuple[str, str, str] = ("ID", "Problem", "Solution"),
) -> Dict[str, Any]:
    if not rows:
        return defn
    out = dict(defn)
    bag = dict(out.get("data") or out.get("mock") or {})
    bag["rag_uploaded_knowledge"] = rows
    pages = []
    for page in out.get("pages") or []:
        if not isinstance(page, dict):
            pages.append(page)
            continue
        blob = f"{page.get('id') or ''} {page.get('title') or ''}".lower()
        if not re.search(r"\brag\b|knowledge|policy", blob):
            pages.append(page)
            continue
        pages.append(
            {
                **page,
                "blocks": [
                    {
                        "type": "dataTable",
                        "title": title,
                        "dataKey": "rag_uploaded_knowledge",
                        "searchable": True,
                        "columns": [
                            {"field": "record_id", "header": headers[0]},
                            {"field": "problem", "header": headers[1]},
                            {"field": "solution", "header": headers[2]},
                        ],
                    }
                ],
            }
        )
    if not any(
        isinstance(page, dict) and re.search(r"\brag\b|knowledge|policy", f"{page.get('id') or ''} {page.get('title') or ''}".lower())
        for page in pages
    ):
        pages.append({
            "id": "policy",
            "title": title,
            "blocks": [{
                "type": "dataTable",
                "title": title,
                "dataKey": "rag_uploaded_knowledge",
                "searchable": True,
                "columns": [
                    {"field": "record_id", "header": headers[0]},
                    {"field": "problem", "header": headers[1]},
                    {"field": "solution", "header": headers[2]},
                ],
            }],
        })
        nav = list(out.get("navigation") or [])
        if not any(isinstance(item, dict) and item.get("pageId") == "policy" for item in nav):
            nav.append({"label": "Policy", "path": "/policy", "pageId": "policy"})
        out["navigation"] = nav
    out["pages"] = pages
    out["data"] = bag
    out["mock"] = dict(bag)
    return out


def apply_rag_upload_to_definition(
    defn: Dict[str, Any],
    upload: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    if not upload or not str(upload.get("text") or "").strip():
        return defn
    out = dict(defn)
    meta = dict(out.get("meta") or {})
    meta["ragDocuments"] = rag_documents_from_upload(upload)
    generated = bool(upload.get("generated"))
    meta["ragSource"] = "generated" if generated else "upload"
    out["meta"] = meta
    text = str(upload.get("text") or "")
    if generated:
        # A policy draft is prose, so its rows are sections rather than ID / problem / solution records.
        rows = [
            {"record_id": f"Section {i + 1}", "problem": chunk.splitlines()[0][:240], "solution": chunk}
            for i, chunk in enumerate(chunk_text(text))
        ]
        return _fill_rag_pages(out, rows, title="Policy document (AI-generated)", headers=("Section", "Starts with", "Text"))
    return _fill_rag_pages(out, _rag_entry_rows(text))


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
            label = "AI-generated policy, approved by the app owner" if doc.get("generated") else "Uploaded knowledge"
            chunks.append((f"rag:{i}:{j}", f"{label} — {fname}:\n{body}"))
    return chunks


def has_uploaded_rag(defn: Dict[str, Any]) -> bool:
    return bool(uploaded_rag_chunks(defn))


def answer_from_uploaded_rag(defn: Dict[str, Any], question: str) -> Optional[str]:
    """Return the uploaded knowledge entry for an ID when the user asks for the problem or solution."""
    import re

    if not has_uploaded_rag(defn):
        return None
    q = question or ""
    if not re.search(r"\b(problem|solution|issue|description|resolve|resolution|what happened)\b", q, re.I):
        return None
    ids = re.findall(r"\b[A-Za-z]{2,8}-\d{2,8}\b", q)
    if not ids:
        return None
    wanted = ids[0].upper()
    meta = defn.get("meta") if isinstance(defn.get("meta"), dict) else {}
    docs = meta.get("ragDocuments") if isinstance(meta.get("ragDocuments"), list) else []
    text = "\n".join(str(doc.get("text") or "") for doc in docs if isinstance(doc, dict))
    if not text.strip():
        return None
    parts = re.split(r"(?=(?:Vendor ID|Ticket ID|ID)\s*:)", text, flags=re.I)
    for part in parts:
        if wanted in part.upper():
            body = part.strip()
            if body:
                return body
    return None