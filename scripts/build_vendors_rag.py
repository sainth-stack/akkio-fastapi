#!/usr/bin/env python3
"""Build vendor RAG PDF: vendor_id, problem statement, solution (2–3 paragraphs)."""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "vendors.csv"
OUT_TXT = ROOT / "vendors-rag-knowledge.txt"
OUT_PDF = ROOT / "vendors-rag-knowledge.pdf"

# Curated problem/solution knowledge keyed by vendor_id (RAG content, not Excel columns).
_KNOWLEDGE = {
    "VND-1001": (
        "Late heat-certificate packets delayed goods receipt for steel coils in Plant A.",
        (
            "Apex Metals must attach mill certificates in the ASN pack before dispatch. "
            "Receiving will reject any coil lot without certificate reference on the delivery note.",
            "Quality confirmed a one-time waiver for the last three lots after vendor emailed PDFs. "
            "Going forward, ASN validation in ERP blocks GR without document link.",
            "Vendor rating stays Low risk while on-time certificate compliance remains above 95%.",
        ),
    ),
    "VND-1002": (
        "PCB batch showed intermittent solder voids on power modules after SMT.",
        (
            "Nova Components opened an 8D and reworked the stencil aperture for the affected SKU. "
            "Incoming inspection now samples five boards per lot for x-ray voids.",
            "Defect rate target is under 2.0%. Current lot holds are released only after FAIR sign-off.",
            "If three consecutive lots fail sampling, the vendor moves to High risk and dual-source RFQ starts.",
        ),
    ),
    "VND-1003": (
        "Shrink film thickness varied below print-spec on month-end rush orders.",
        (
            "Prime Polymers locked a controlled recipe and shared CPK charts for film gauge. "
            "Packaging line will not change film supplier mid-run without change control.",
            "A buffer of two weeks of approved film is held in WH-East for peak months.",
            "Vendor remains preferred for packaging while defect rate stays under 2%.",
        ),
    ),
    "VND-1004": (
        "Bolt hardness out of range caused line stoppages on assembly cell 3.",
        (
            "Orbit Fasteners is on a Corrective Action Plan. Every lot needs hardness certificate and "
            "third-party lab spot check until three clean lots are accepted.",
            "Buyer reduced open POs by 40% and activated ForgeWorks as alternate for M8/M10 fasteners.",
            "Risk stays High until on-time delivery exceeds 88% and defect rate falls below 2.5%.",
        ),
    ),
    "VND-1005": (
        "Inbound truck dwell time at gate exceeded SLA during monsoon week.",
        (
            "Summit Logistics must pre-book dock slots 24 hours ahead and send e-POD within 4 hours of unload.",
            "Plant logistics will fine missed slots per contract clause 4.2. Alternate ClearPath lanes cover "
            "overflow on peak Fridays.",
            "Medium risk continues until average dock compliance is above 90% for two months.",
        ),
    ),
    "VND-1006": (
        "Sensor calibration drift reported on temperature probes after 90 days.",
        (
            "Helix Sensors extended warranty calibration to 180 days and shipped a field recalibration kit.",
            "Maintenance logs probe serials against work orders; failed probes return under RMA within 5 days.",
            "Vendor remains Low risk and preferred electronics source while OTD stays above 90%.",
        ),
    ),
    "VND-1007": (
        "Casting porosity caused scrap on housing batch HF-220.",
        (
            "Delta Castings must run process FMEA and share melt charts before the next heat. "
            "Incoming QC holds all housing lots for density check.",
            "Spend is capped until scrap rate on this SKU is under 1.5%. Alternate casting RFQ is open.",
            "Risk level High until three consecutive heats pass without porosity escapes.",
        ),
    ),
    "VND-1008": (
        "Label adhesive failed humidity chamber on export cartons.",
        (
            "Bright Labels switched adhesive grade and provided humidity test reports for the new stock.",
            "Warehouse will quarantine old label rolls. Only lots with certificate BRG-ADH-2 may be used.",
            "Vendor stays Low risk; packaging buyer keeps Bright Labels as primary for export SKUs.",
        ),
    ),
    "VND-1009": (
        "Machined bracket tolerances drifted on OD after tool change.",
        (
            "ForgeWorks India must lock tool-life counters and send first-article for every tool change.",
            "SQA will audit the shop once this quarter. Partial lots may ship only with 100% OD gauge.",
            "High risk until Cpk on critical dimensions is at least 1.33 for two months.",
        ),
    ),
    "VND-1010": (
        "Missing temperature recorder on cold-chain spare parts lane.",
        (
            "ClearPath Freight must use GPS + temperature loggers on every cold-chain consignment.",
            "Shipments without logger data are refused at gate. Contract addendum was signed last week.",
            "Medium risk until logger compliance hits 100% for eight consecutive weeks.",
        ),
    ),
    "VND-1011": (
        "Firmware revision mismatch on control boards delayed FAT.",
        (
            "NanoTech Boards will flash agreed firmware revision NTB-4.2.1 before packing and print it on the box label.",
            "Engineering rejects any board with older firmware. RMA turnaround target is 7 days.",
            "Medium risk until firmware escape rate is zero for one quarter.",
        ),
    ),
    "VND-1012": (
        "Corrugated flute strength below drop-test requirement.",
        (
            "GreenPack Solutions upgraded board grade and shared ISTA drop-test results.",
            "Packaging engineering approved the new board for domestic SKUs first; export SKUs follow next month.",
            "Vendor remains Low risk preferred packaging partner for eco SKUs.",
        ),
    ),
    "VND-1013": (
        "Coil width variance caused blanking scrap spikes.",
        (
            "SteelArc Suppliers must hold width tolerance to ±0.5 mm and report SPC with each heat.",
            "Blanking cell scrap target is under 1.2%. Excess scrap charges apply per PO terms.",
            "Medium risk until width Cpk is sustained above 1.0 for 60 days.",
        ),
    ),
    "VND-1014": (
        "Counterfeit grade marking suspected on a bolt lot.",
        (
            "QuickBolt Traders is suspended for new POs. All open inventory is quarantined for PMI testing.",
            "Procurement escalated to legal and opened dual source with Orbit Fasteners and ForgeWorks.",
            "Risk remains High until investigation closes and ISO certificates are revalidated.",
        ),
    ),
    "VND-1015": (
        "Missed line-side milk-run windows for kanban bins.",
        (
            "Skyline Couriers must sync milk-run GPS ETA with the plant MES dock board.",
            "Two missed windows in a week trigger a temporary capacity cut and ClearPath backup.",
            "Medium risk until on-time milk-run rate exceeds 92% for six weeks.",
        ),
    ),
}


def build_text(rows: list[dict[str, str]]) -> str:
    parts = [
        "Vendor scorecard knowledge (RAG)",
        "Each entry: Vendor ID, description (problem statement), solution (2–3 paragraphs).",
        "",
    ]
    for row in rows:
        vid = (row.get("vendor_id") or "").strip()
        name = (row.get("vendor_name") or "").strip()
        if not vid:
            continue
        problem, paras = _KNOWLEDGE.get(
            vid,
            (
                f"Operational follow-up required for {name}.",
                (
                    f"{name} ({vid}) is monitored on spend, on-time delivery, and defect rate.",
                    "Buyer and SQA review scorecard monthly and open CAPA when thresholds are breached.",
                    "Escalate to High risk if delivery or quality targets miss for two consecutive months.",
                ),
            ),
        )
        parts.append(f"Vendor ID: {vid}")
        parts.append(f"Vendor name: {name}")
        parts.append("")
        parts.append(f"Description (problem statement): {problem}")
        parts.append("")
        parts.append("Solution:")
        for p in paras:
            parts.append(p)
        parts.append("")
        parts.append("---")
        parts.append("")
    return "\n".join(parts).strip() + "\n"


def write_pdf(text: str, path: Path) -> None:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="VendorId", parent=styles["Heading2"], fontSize=12, spaceAfter=6))

    def esc(s: str) -> str:
        return s.replace("&", "&amp;").replace("<", "&lt;")

    story = [
        Paragraph(esc("Vendor scorecard RAG knowledge"), styles["Heading1"]),
        Paragraph(
            esc("Vendor ID, problem description, and solution (2–3 paragraphs per vendor)."),
            styles["BodyText"],
        ),
        Spacer(1, 12),
    ]
    for block in text.split("---"):
        block = block.strip()
        if not block or block.startswith("Vendor scorecard knowledge"):
            continue
        for line in block.splitlines():
            line = line.strip()
            if not line:
                story.append(Spacer(1, 4))
                continue
            if line.startswith("Vendor ID:"):
                story.append(Paragraph(esc(line), styles["VendorId"]))
            elif line.startswith("Description") or line.startswith("Vendor name") or line == "Solution:":
                if ":" in line:
                    k, v = line.split(":", 1)
                    story.append(Paragraph(f"<b>{esc(k)}:</b> {esc(v.strip())}", styles["BodyText"]))
                else:
                    story.append(Paragraph(f"<b>{esc(line)}</b>", styles["BodyText"]))
            else:
                story.append(Paragraph(esc(line), styles["BodyText"]))
        story.append(Spacer(1, 10))

    doc = SimpleDocTemplate(str(path), pagesize=letter, topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    doc.build(story)


def main() -> None:
    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    text = build_text(rows)
    OUT_TXT.write_text(text, encoding="utf-8")
    write_pdf(text, OUT_PDF)
    print(f"Wrote {OUT_TXT} and {OUT_PDF} ({len(rows)} vendors)")


if __name__ == "__main__":
    main()
