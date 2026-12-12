"""Minimal text → PDF helper (no reportlab). Used for RAG export downloads."""
from __future__ import annotations

import re
from typing import List


def _to_latin1(s: str) -> str:
    out: List[str] = []
    for ch in s or "":
        code = ord(ch)
        if code in (0x09,):  # tab → space
            out.append(" ")
            continue
        if code < 32:
            continue
        if code == 0x20AC:
            out.append("EUR")
        elif code == 0x20B9:
            out.append("INR")
        elif code in (0x2013, 0x2014, 0x2212):
            out.append("-")
        elif code in (0x2018, 0x2019):
            out.append("'")
        elif code in (0x201C, 0x201D):
            out.append('"')
        elif code == 0x2026:
            out.append("...")
        elif code in (0x00B7, 0x2022, 0x25A0):
            out.append("-")
        elif code == 0x00D7:
            out.append("x")
        elif code <= 0xFF:
            out.append(ch)
        else:
            out.append("?")
    return "".join(out)


def _escape_pdf(s: str) -> str:
    return _to_latin1(s).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _wrap(text: str, max_chars: int = 90) -> List[str]:
    lines: List[str] = []
    for raw in (text or "").replace("\r\n", "\n").split("\n"):
        line = raw if raw else " "
        if len(line) <= max_chars:
            lines.append(line)
            continue
        rest = line
        while len(rest) > max_chars:
            cut = rest.rfind(" ", 0, max_chars)
            if cut < max_chars // 2:
                cut = max_chars
            lines.append(rest[:cut])
            rest = rest[cut:].lstrip()
        if rest:
            lines.append(rest)
    return lines or [" "]


def build_text_pdf(title: str, body: str) -> bytes:
    """Build a simple multi-page Helvetica PDF from plain text."""
    page_w, page_h = 612, 792
    margin = 54
    font_size, title_size, line_h = 10, 14, 14
    usable = page_h - margin * 2 - title_size - 24
    per_page = max(1, usable // line_h)
    all_lines = _wrap(body, 90)
    pages = [all_lines[i : i + per_page] for i in range(0, len(all_lines), per_page)] or [[" "]]

    objects: List[str] = []

    def add(obj: str) -> int:
        objects.append(obj)
        return len(objects)

    add("<< /Type /Catalog /Pages 2 0 R >>")
    pages_idx = add("")  # placeholder
    add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids: List[int] = []

    for page_i, page_lines in enumerate(pages):
        content_id = len(objects) + 2
        page_id = len(objects) + 1
        page_ids.append(page_id)
        heading = title if page_i == 0 else f"{title} (cont.)"
        stream_parts = [
            "BT",
            f"/F1 {title_size} Tf",
            f"{margin} {page_h - margin - title_size} Td",
            f"({_escape_pdf(heading)}) Tj",
            f"/F1 {font_size} Tf",
            f"0 -{title_size + 10} Td",
        ]
        for i, line in enumerate(page_lines):
            if i:
                stream_parts.append(f"0 -{line_h} Td")
            stream_parts.append(f"({_escape_pdf(line)}) Tj")
        stream_parts.append("ET")
        stream = "\n".join(stream_parts)
        add(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w} {page_h}] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 3 0 R >> >> >>"
        )
        add(f"<< /Length {len(stream.encode('latin-1'))} >>\nstream\n{stream}\nendstream")

    objects[pages_idx - 1] = (
        f"<< /Type /Pages /Kids [{' '.join(f'{i} 0 R' for i in page_ids)}] "
        f"/Count {len(page_ids)} >>"
    )

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{i} 0 obj\n".encode("latin-1"))
        out.extend(obj.encode("latin-1"))
        out.extend(b"\nendobj\n")
    xref = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF".encode("latin-1")
    )
    return bytes(out)


def safe_pdf_filename(name: str, suffix: str = "-rag-data.pdf") -> str:
    base = re.sub(r"[^\w.-]+", "-", (name or "app").strip()) or "app"
    base = re.sub(r"-+", "-", base).strip("-")[:60] or "app"
    return f"{base}{suffix}"
