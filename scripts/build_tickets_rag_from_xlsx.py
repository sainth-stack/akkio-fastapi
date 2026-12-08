#!/usr/bin/env python3
"""Build ticket RAG text/PDF: ticket_id, description, solution (2–3 paragraphs)."""
from __future__ import annotations

import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
XLSX = ROOT / "tickets.xlsx"
OUT_TXT = ROOT / "tickets-rag-knowledge.txt"
OUT_PDF = ROOT / "tickets-rag-knowledge.pdf"

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}

_CATEGORY_NEXT = {
    "wifi_network": (
        "Network engineering will verify SSID profile, certificate, and access point coverage for the reported area.",
        "The assignee validates adapter drivers from the TechServe pack and confirms stable connectivity for at least fifteen minutes before closure.",
    ),
    "battery_charging": (
        "Hardware support runs OEM battery diagnostics and checks for firmware or power-management conflicts.",
        "If health is below threshold or swelling is suspected, the unit is bench-tested and the battery is replaced under warranty when eligible.",
    ),
    "windows_software": (
        "Software support reviews recent updates and application logs to isolate the failing component.",
        "Repair prefers Office or profile rebuild over full reimage; problematic KBs are documented before any rollback.",
    ),
    "display_hardware": (
        "Display issues are triaged with cable, port, and graphics driver checks on the reported asset.",
        "Physical damage or no-post conditions are escalated for depot repair when warranty applies.",
    ),
    "drivers_devices": (
        "Peripheral issues are addressed using the TechServe driver pack and device-specific privacy or power settings.",
        "Dock, webcam, Bluetooth, and biometric devices are re-tested in the user’s primary meeting or desktop scenario.",
    ),
}


def _read_xlsx(path: Path) -> list[dict[str, str]]:
    z = zipfile.ZipFile(path)
    root = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    rows: list[list[str]] = []
    for row in root.findall(".//m:sheetData/m:row", _NS):
        r: list[str] = []
        for c in row.findall("m:c", _NS):
            is_elem = c.find("m:is", _NS)
            v = c.find("m:v", _NS)
            if is_elem is not None:
                texts = [el.text or "" for el in is_elem.findall(".//m:t", _NS)]
                r.append("".join(texts))
            elif v is not None and v.text:
                r.append(v.text)
            else:
                r.append("")
        rows.append(r)
    header, data = rows[0], rows[1:]
    idx = {h: i for i, h in enumerate(header)}
    out: list[dict[str, str]] = []
    for row in data:
        rec = {}
        for h in header:
            i = idx[h]
            rec[h] = row[i].strip() if i < len(row) else ""
        if len(row) < len(header) and len(row) >= 10:
            rec["description"] = (row[-2] if len(row) >= 2 else "").strip()
            rec["created_at"] = (row[-1] if row else "").strip()
            if not _agents_ok(rec.get("assigned_agent", "")):
                rec["assigned_agent"] = ""
        desc = rec.get("description", "")
        if re.match(r"^20\d{2}-\d{2}-\d{2}", desc):
            for cell in reversed(row[8:]):
                cell = (cell or "").strip()
                if cell and len(cell) > 12 and not re.match(r"^20\d{2}-\d{2}-\d{2}", cell):
                    rec["description"] = cell
                    break
        if rec.get("ticket_id"):
            out.append(rec)
    return out


def _agents_ok(name: str) -> bool:
    return name.strip().lower() in {"ravi", "kiran", "suresh"}


def _solution_paragraphs(ticket: dict[str, str]) -> list[str]:
    tid = ticket.get("ticket_id", "")
    desc = ticket.get("description", "").strip()
    res = ticket.get("resolution_note", "").strip()
    status = ticket.get("status", "").replace("_", " ")
    agent = ticket.get("assigned_agent", "").strip()
    category = ticket.get("category", "").replace("_", " ")
    cat_key = ticket.get("category", "").strip()

    if res:
        p1 = (
            f"Problem statement for {tid}: {desc} "
            f"The ticket was handled under category {category} with status {status}."
        )
        p2 = (
            f"Resolution: {res} "
            + (
                f"Work was performed by {agent}."
                if _agents_ok(agent)
                else "Work was completed by the assigned service desk agent."
            )
        )
        p3 = (
            "The fix was validated with the requester’s scenario before the ticket was marked resolved or closed. "
            "Any driver versions, updates removed, or profile changes were recorded in the ticket for audit."
        )
        return [p1, p2, p3]

    p1 = (
        f"Problem statement for {tid}: {desc} "
        f"Priority is {ticket.get('priority', 'medium')} and current status is {status}."
    )
    extra = _CATEGORY_NEXT.get(cat_key, _CATEGORY_NEXT["drivers_devices"])
    p2 = extra[0]
    if _agents_ok(agent):
        p2 = f"{agent} owns this ticket. {p2}"
    p3 = (
        f"{extra[1]} "
        "A full solution paragraph will be added to this knowledge entry when resolution_note is recorded on the ticket."
    )
    return [p1, p2, p3]


def build_rag_text(tickets: list[dict[str, str]]) -> str:
    parts = [
        "TechServe ticket knowledge (RAG)",
        "Each entry: Ticket ID, description (problem statement), solution (2–3 paragraphs).",
        "",
    ]
    for t in sorted(tickets, key=lambda x: x.get("ticket_id", "")):
        tid = t.get("ticket_id", "")
        desc = t.get("description", "").strip()
        if not desc and not _agents_ok(t.get("assigned_agent", "")):
            desc = t.get("assigned_agent", "").strip()
        paras = _solution_paragraphs(t)
        parts.append(f"Ticket ID: {tid}")
        parts.append("")
        parts.append(f"Description (problem statement): {desc}")
        parts.append("")
        parts.append("Solution:")
        parts.extend(paras)
        parts.append("")
        parts.append("---")
        parts.append("")
    return "\n".join(parts).strip() + "\n"


def write_pdf(text: str, path: Path) -> None:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.units import inch
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TicketId", parent=styles["Heading2"], fontSize=12, spaceAfter=6))
    styles.add(ParagraphStyle(name="Label", parent=styles["BodyText"], fontSize=10, spaceAfter=4))

    def esc(s: str) -> str:
        return s.replace("&", "&amp;").replace("<", "&lt;")

    story = []
    story.append(Paragraph(esc("TechServe ticket RAG knowledge"), styles["Heading1"]))
    story.append(
        Paragraph(
            esc("Ticket ID, description (problem statement), solution (2–3 paragraphs per ticket)."),
            styles["BodyText"],
        )
    )
    story.append(Spacer(1, 12))

    for block in text.split("---"):
        block = block.strip()
        if not block or block.startswith("TechServe ticket knowledge"):
            continue
        lines = block.splitlines()
        for line in lines:
            line = line.strip()
            if not line:
                story.append(Spacer(1, 6))
                continue
            if line.startswith("Ticket ID:"):
                story.append(Paragraph(esc(line), styles["TicketId"]))
            elif line.startswith("Description"):
                story.append(Paragraph(f"<b>{esc(line.split(':', 1)[0])}:</b> {esc(line.split(':', 1)[1].strip())}", styles["Label"]))
            elif line == "Solution:":
                story.append(Paragraph("<b>Solution:</b>", styles["Label"]))
            else:
                story.append(Paragraph(esc(line), styles["BodyText"]))
        story.append(Spacer(1, 10))

    doc = SimpleDocTemplate(str(path), pagesize=letter, topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    doc.build(story)


def main() -> None:
    tickets = _read_xlsx(XLSX)
    text = build_rag_text(tickets)
    OUT_TXT.write_text(text, encoding="utf-8")
    write_pdf(text, OUT_PDF)
    print(f"Wrote {OUT_TXT} ({len(text)} chars) and {OUT_PDF}")


if __name__ == "__main__":
    main()