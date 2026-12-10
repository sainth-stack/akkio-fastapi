"""Compute answers from uploaded source rows (pandas-style) before generic RAG chat.

Works for tickets, manufacturing, vendor, inventory, or any tabular upload:
count / sum / avg / top-N / breakdown / filter / ID lookup.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app_builder.services.operational_metrics_compute import _num
from app_builder.services.prompt_source_upload import SOURCE_KEY


def _source_rows(defn: Dict[str, Any]) -> List[Dict[str, Any]]:
    bag = defn.get("data") if isinstance(defn.get("data"), dict) else {}
    rows = bag.get(SOURCE_KEY)
    if isinstance(rows, list) and rows:
        return [r for r in rows if isinstance(r, dict)]
    for key, val in bag.items():
        if str(key).startswith("source_") and isinstance(val, list) and val and isinstance(val[0], dict):
            return [r for r in val if isinstance(r, dict)]
    return []


def _profile(defn: Dict[str, Any]) -> Dict[str, Any]:
    meta = defn.get("meta") if isinstance(defn.get("meta"), dict) else {}
    return meta.get("dataProfile") if isinstance(meta.get("dataProfile"), dict) else {}


def _cols(rows: List[Dict[str, Any]]) -> List[str]:
    if not rows:
        return []
    return list(rows[0].keys())


def _measure_fields(rows: List[Dict[str, Any]], profile: Optional[Dict[str, Any]] = None) -> List[str]:
    if not rows:
        return []
    out: List[str] = []
    if profile:
        for key in ("primaryMeasure",):
            m = str(profile.get(key) or "")
            if m and m in rows[0]:
                out.append(m)
        for m in profile.get("measures") or []:
            if str(m) in rows[0] and str(m) not in out:
                out.append(str(m))
        for col in profile.get("columns") or []:
            if not isinstance(col, dict):
                continue
            if col.get("role") in ("measure", "currency", "rate"):
                f = str(col.get("field") or "")
                if f and f in rows[0] and f not in out:
                    out.append(f)
    sample = rows[0]
    for key, val in sample.items():
        if key in out:
            continue
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            out.append(str(key))
        elif _num(val) is not None:
            out.append(str(key))
    prefer = (
        "annual_spend_inr_lakh",
        "spend",
        "order_value",
        "quantity_on_hand",
        "on_hand",
        "unit_cost",
        "on_time_delivery_pct",
        "defect_rate_pct",
        "oee",
        "downtime_hours",
        "mtbf_hours",
        "mttr_hours",
    )
    ordered = [f for f in prefer if f in out]
    ordered.extend(f for f in out if f not in ordered)
    return ordered


def _label_fields(rows: List[Dict[str, Any]], profile: Optional[Dict[str, Any]] = None) -> List[str]:
    prefer = (
        "vendor_name",
        "vendor",
        "sku",
        "product_name",
        "material",
        "material_name",
        "machine",
        "equipment",
        "po_number",
        "work_order_id",
        "name",
        "title",
    )
    cols = set(_cols(rows))
    out: List[str] = []
    if profile:
        pl = str(profile.get("primaryLabel") or "")
        if pl and pl in cols:
            out.append(pl)
        for col in profile.get("columns") or []:
            if isinstance(col, dict) and col.get("role") in ("label", "identifier"):
                f = str(col.get("field") or "")
                if f in cols and f not in out:
                    out.append(f)
    for c in prefer:
        if c in cols and c not in out:
            out.append(c)
    return out


def _category_fields(rows: List[Dict[str, Any]], profile: Optional[Dict[str, Any]] = None) -> List[str]:
    prefer = (
        "status",
        "priority",
        "category",
        "risk_level",
        "warehouse",
        "plant",
        "production_line",
        "region",
        "location",
        "shift",
        "vendor_rating_out_of_5",
    )
    cols = set(_cols(rows))
    out: List[str] = []
    if profile:
        pc = str(profile.get("primaryCategory") or "")
        if pc and pc in cols:
            out.append(pc)
        for c in profile.get("categories") or []:
            if str(c) in cols and str(c) not in out:
                out.append(str(c))
        for col in profile.get("columns") or []:
            if isinstance(col, dict) and col.get("role") == "category":
                f = str(col.get("field") or "")
                if f in cols and f not in out:
                    out.append(f)
    for c in prefer:
        if c in cols and c not in out:
            out.append(c)
    return out


def _fmt_num(n: float, field: str = "") -> str:
    fl = (field or "").lower()
    if "pct" in fl or "rate" in fl or "percent" in fl or fl in ("oee",):
        return f"{n:.1f}%"
    if "inr_lakh" in fl or fl == "spend":
        if abs(n) >= 100:
            return f"₹{n / 100:.2f} Cr" if n >= 10000 else f"₹{n:,.0f} L"
        return f"₹{n:,.1f} L"
    if abs(n) >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if abs(n) >= 1_000:
        return f"{n:,.0f}"
    if abs(n - round(n)) < 1e-9:
        return f"{int(round(n)):,}"
    return f"{n:,.2f}"


def _human(field: str) -> str:
    return (field or "").replace("_", " ").strip() or "value"


def _match_field(question: str, fields: Sequence[str]) -> Optional[str]:
    q = (question or "").lower()
    best: Optional[str] = None
    best_len = 0
    for f in fields:
        tokens = [t for t in re.split(r"[_\s]+", f.lower()) if t and t not in {"id", "pct", "of"}]
        needle = f.replace("_", " ").lower()
        if needle and needle in q and len(needle) > best_len:
            best, best_len = f, len(needle)
            continue
        if tokens and all(t in q for t in tokens) and len(needle) > best_len:
            best, best_len = f, len(needle)
    return best


def _match_category_value(question: str, rows: List[Dict[str, Any]], field: str) -> Optional[str]:
    q = (question or "").lower()
    values = sorted(
        {str(r.get(field) or "").strip() for r in rows if str(r.get(field) or "").strip()},
        key=len,
        reverse=True,
    )
    for val in values:
        low = val.lower()
        if len(low) < 2:
            continue
        if re.search(rf"\b{re.escape(low)}\b", q) or low.replace("_", " ") in q.replace("_", " "):
            return val
        if low.replace("_", "") in q.replace(" ", "").replace("_", ""):
            return val
    return None


def _group_sum(rows: List[Dict[str, Any]], by: str, measure: str) -> List[Tuple[str, float]]:
    acc: Dict[str, float] = defaultdict(float)
    for r in rows:
        key = str(r.get(by) or "—").strip() or "—"
        acc[key] += _num(r.get(measure)) or 0.0
    return sorted(acc.items(), key=lambda x: x[1], reverse=True)


def _group_mean(rows: List[Dict[str, Any]], by: str, measure: str) -> List[Tuple[str, float]]:
    sums: Dict[str, float] = defaultdict(float)
    counts: Dict[str, int] = defaultdict(int)
    for r in rows:
        key = str(r.get(by) or "—").strip() or "—"
        n = _num(r.get(measure))
        if n is None:
            continue
        sums[key] += n
        counts[key] += 1
    out = [(k, sums[k] / counts[k]) for k in sums if counts[k]]
    out.sort(key=lambda x: x[1], reverse=True)
    return out


def _group_count(rows: List[Dict[str, Any]], by: str) -> List[Tuple[str, int]]:
    c = Counter(str(r.get(by) or "—").strip() or "—" for r in rows)
    return sorted(c.items(), key=lambda x: x[1], reverse=True)


def _lookup_row(rows: List[Dict[str, Any]], question: str, id_fields: Sequence[str]) -> Optional[Dict[str, Any]]:
    q = question or ""
    for field in id_fields:
        # quoted or bare token that looks like an ID
        for m in re.finditer(r"[\"'`]([A-Za-z0-9][A-Za-z0-9\-_/]{1,40})[\"'`]", q):
            want = m.group(1).strip().upper()
            hit = next((r for r in rows if str(r.get(field) or "").strip().upper() == want), None)
            if hit:
                return hit
        for m in re.finditer(r"\b([A-Z]{1,6}[-_]?\d{2,})\b", q, re.I):
            want = m.group(1).strip().upper()
            hit = next((r for r in rows if str(r.get(field) or "").strip().upper() == want), None)
            if hit:
                return hit
        # exact label match for short names
        for r in rows:
            val = str(r.get(field) or "").strip()
            if len(val) >= 3 and val.lower() in q.lower():
                return r
    return None


def _format_row(row: Dict[str, Any], prefer: Sequence[str]) -> str:
    bits: List[str] = []
    for k in prefer:
        if k in row and row.get(k) not in (None, ""):
            bits.append(f"{_human(k)}={row.get(k)}")
    if not bits:
        for k, v in list(row.items())[:8]:
            if v not in (None, ""):
                bits.append(f"{_human(k)}={v}")
    return " · ".join(bits)


def _try_ticket_answer(defn: Dict[str, Any], rows: List[Dict[str, Any]], question: str) -> Optional[str]:
    cols = set(_cols(rows))
    meta = defn.get("meta") if isinstance(defn.get("meta"), dict) else {}
    profile = meta.get("dataProfile") if isinstance(meta.get("dataProfile"), dict) else {}
    is_ticket = str(profile.get("blueprint") or "") == "support_tickets" or (
        "ticket_id" in cols and ("status" in cols or "priority" in cols)
    )
    if not is_ticket:
        return None

    from app_builder.services.ticket_analytics import _count_by_field, support_ticket_kpis

    q = (question or "").lower()
    kpis = support_ticket_kpis(rows, profile)

    tid_match = re.search(r"\b(vls-\d+)\b", q, re.I)
    if tid_match:
        want = tid_match.group(1).upper()
        row = next((r for r in rows if str(r.get("ticket_id") or "").upper() == want), None)
        if row:
            bits = [
                f"**{want}**",
                f"status={row.get('status')}",
                f"priority={row.get('priority')}",
                f"category={row.get('category')}",
                f"agent={row.get('assigned_agent')}",
            ]
            if row.get("description"):
                bits.append(f"issue: {row.get('description')}")
            if row.get("resolution_note"):
                bits.append(f"resolution: {row.get('resolution_note')}")
            return " · ".join(str(b) for b in bits if b)

    agents = ("ravi", "kiran", "suresh")
    named_agent = next((a for a in agents if a in q), "")
    if named_agent and re.search(r"\bhow many\b|\bcount\b|\btickets?\b", q):
        agent_title = named_agent.title()
        n = sum(1 for r in rows if str(r.get("assigned_agent") or "").strip().lower() == named_agent)
        if re.search(r"\bopen\b|\bin.?progress\b|\bassigned\b|\bunassigned\b|\bwaiting\b", q):
            open_st = {"open", "assigned", "in_progress", "unassigned", "waiting_for_requester"}
            n = sum(
                1
                for r in rows
                if str(r.get("assigned_agent") or "").strip().lower() == named_agent
                and str(r.get("status") or "").lower().replace(" ", "_") in open_st
            )
            return f"**{n}** open tickets assigned to {agent_title}."
        return f"**{n}** tickets assigned to {agent_title} (all statuses)."

    if re.search(r"\bcritical\b", q) and re.search(r"\bhow many\b|\bcount\b|\bopen\b", q):
        return f"Open **critical** tickets: **{kpis.get('critical_open_tickets', '0')}**."
    if re.search(r"\bopen\b", q) and re.search(r"\bhow many\b|\bcount\b|\bnumber of\b", q):
        return f"Open tickets: **{kpis.get('tickets_open', '0')}**."
    if re.search(r"\bclosed\b|\bresolved\b", q) and re.search(r"\bhow many\b|\bcount\b", q):
        return f"Closed / resolved tickets: **{kpis.get('tickets_closed', '0')}**."
    if re.search(r"\bresolution rate\b|\bresolution\b.*\brate\b", q):
        return f"Resolution rate: **{kpis.get('resolution_rate_pct', '0%')}**."
    if re.search(r"\bby\s+status\b|\bstatus\b.*\bbreakdown\b", q):
        items = _count_by_field(rows, "status")
        lines = [f"- **{r.get('status')}**: {int(r.get('ticket_count', 0))}" for r in items[:8]]
        return "Tickets by status:\n" + "\n".join(lines)
    if re.search(r"\bby\s+priority\b|\bpriority\b.*\bbreakdown\b", q):
        items = _count_by_field(rows, "priority")
        lines = [f"- **{r.get('priority')}**: {int(r.get('ticket_count', 0))}" for r in items[:8]]
        return "Tickets by priority:\n" + "\n".join(lines)
    if re.search(r"\bwifi\b|wifi_network", q) and re.search(r"\bhow many\b|\bcount\b|\bopen\b", q):
        n = sum(
            1
            for r in rows
            if "wifi" in str(r.get("category") or "").lower()
            and str(r.get("status") or "").lower().replace(" ", "_") not in ("closed", "resolved")
        )
        return f"**{n}** open `wifi_network` tickets."
    if re.search(r"\bhow many\b|\bcount\b|\bnumber of\b", q) and re.search(r"\bticket", q):
        return f"Total tickets in your upload: **{kpis.get('total_tickets', str(len(rows)))}**."
    return None


def _try_generic_answer(
    rows: List[Dict[str, Any]],
    question: str,
    *,
    profile: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """SQL/pandas-style answers for any manufacturing / vendor / inventory / generic sheet."""
    if not rows:
        return None
    q = (question or "").lower()
    measures = _measure_fields(rows, profile)
    labels = _label_fields(rows, profile)
    cats = _category_fields(rows, profile)
    cols = _cols(rows)
    id_fields = [
        c
        for c in cols
        if re.search(r"(^id$|_id$|sku|po_number|work_order|ticket_id|vendor_id|asset_tag)", c, re.I)
    ]
    if not id_fields:
        id_fields = labels[:3]

    # Filter first: how many with status=X / category=Y
    if re.search(r"\bhow many\b|\bcount\b|\bnumber of\b", q):
        for cat in cats:
            val = _match_category_value(q, rows, cat)
            if val:
                n = sum(1 for r in rows if str(r.get(cat) or "").strip().lower() == val.lower())
                return f"**{n}** rows where {_human(cat)} = **{val}**."

    # Totals / distinct counts
    if re.search(r"\bhow many\b|\bcount\b|\bnumber of\b|\btotal\b", q) and re.search(
        r"\brow|record|item|entry|sku|material|vendor|supplier|order|machine|asset\b",
        q,
    ):
        if re.search(r"\bhigh.?risk|risk", q) and "risk_level" in cols:
            n = sum(1 for r in rows if "high" in str(r.get("risk_level") or r.get("risk") or "").lower())
            return f"There are **{n}** high-risk rows in your uploaded data."
        for field, word in (
            ("vendor_id", r"\bvendor"),
            ("vendor_name", r"\bvendor|\bsupplier"),
            ("sku", r"\bsku|\bmaterial"),
            ("product_name", r"\bproduct|\bmaterial"),
            ("machine", r"\bmachine|\bequipment"),
        ):
            if field in cols and re.search(word, q):
                n = len({str(r.get(field) or "") for r in rows if str(r.get(field) or "").strip()})
                return f"**{n}** distinct {_human(field)} values in your upload ({len(rows)} rows)."
        return f"Your uploaded sheet has **{len(rows)}** rows."

    # ID / name lookup
    if re.search(r"\bshow\b|\bfind\b|\bdetails?\b|\bwhat about\b|\btell me\b|\blookup\b|\bfor\b", q) or re.search(
        r"\b[A-Z]{1,6}[-_]?\d{2,}\b", question or "", re.I
    ):
        hit = _lookup_row(rows, question, id_fields)
        if hit:
            prefer = list(dict.fromkeys([*id_fields[:2], *labels[:2], *cats[:3], *measures[:4]]))
            return _format_row(hit, prefer)

    # Total / sum of a measure
    measure = _match_field(q, measures) or (measures[0] if measures else "")
    if measure and re.search(r"\btotal\b|\bsum\b|\boverall\b", q):
        total = sum(_num(r.get(measure)) or 0 for r in rows)
        return f"Total {_human(measure)}: **{_fmt_num(total, measure)}** (across {len(rows)} rows)."

    # Average of a measure / rate
    if measure and re.search(r"\baverage\b|\bavg\b|\bmean\b", q):
        vals = [_num(r.get(measure)) for r in rows]
        nums = [v for v in vals if v is not None]
        if nums:
            return f"Average {_human(measure)}: **{_fmt_num(sum(nums) / len(nums), measure)}**."

    # On-time / delivery convenience
    if re.search(r"\bon.?time\b|delivery", q):
        field = next((f for f in measures if "on_time" in f or "delivery" in f), "")
        if field:
            vals = [_num(r.get(field)) for r in rows]
            nums = [v for v in vals if v is not None]
            if nums:
                return f"Average **{_human(field)}**: **{_fmt_num(sum(nums) / len(nums), field)}**."

    # High risk list
    if re.search(r"\bhigh.?risk", q) and "risk_level" in cols:
        high = [r for r in rows if "high" in str(r.get("risk_level") or "").lower()]
        names: List[str] = []
        for c in labels:
            names = [str(r.get(c) or "") for r in high if str(r.get(c) or "").strip()][:8]
            if names:
                break
        if names:
            suffix = f" ({len(high)} total)." if len(high) > len(names) else "."
            return "High-risk: " + ", ".join(names) + suffix
        return f"**{len(high)}** rows are marked high risk."

    label_col = labels[0] if labels else None
    cat_col = cats[0] if cats else None
    group_col = None
    for cand in (*cats, *labels):
        if re.search(rf"\bby\s+{_human(cand)}\b|\b{_human(cand)}\b.*\bbreakdown\b|\bbreakdown\b.*\b{_human(cand)}\b", q):
            group_col = cand
            break
    if not group_col and re.search(r"\bby\b|\bbreakdown\b|\bcompare\b|\bper\b", q):
        group_col = cat_col or label_col

    # Top / highest
    if label_col and measure and re.search(r"\btop\b|\bhighest\b|\bmost\b|\blargest\b|\bbiggest\b", q):
        ranked = _group_sum(rows, label_col, measure)
        if ranked:
            lines = [f"- **{name}**: {_fmt_num(val, measure)}" for name, val in ranked[:5]]
            return f"Top by {_human(measure)}:\n" + "\n".join(lines)

    # Lowest / least
    if label_col and measure and re.search(r"\blowest\b|\bleast\b|\bsmallest\b|\bworst\b", q):
        ranked = _group_sum(rows, label_col, measure)
        if ranked:
            ranked = list(reversed(ranked[-5:]))
            lines = [f"- **{name}**: {_fmt_num(val, measure)}" for name, val in ranked]
            return f"Lowest by {_human(measure)}:\n" + "\n".join(lines)

    # Breakdown / by group
    if group_col and measure and re.search(r"\bby\b|\bbreakdown\b|\bcompare\b|\bper\b", q):
        if re.search(r"\baverage\b|\bavg\b|\bmean\b|pct|rate|percent|oee", q) or "pct" in measure or "rate" in measure:
            ranked = _group_mean(rows, group_col, measure)
        else:
            ranked = _group_sum(rows, group_col, measure)
        if len(ranked) >= 1:
            lines = [f"- **{name}**: {_fmt_num(val, measure)}" for name, val in ranked[:8]]
            return f"{_human(measure).title()} by {_human(group_col)}:\n" + "\n".join(lines)

    if group_col and re.search(r"\bby\b|\bbreakdown\b|\bcount\b|\bhow many\b", q) and not measure:
        ranked = _group_count(rows, group_col)
        if ranked:
            lines = [f"- **{name}**: {cnt}" for name, cnt in ranked[:8]]
            return f"Count by {_human(group_col)}:\n" + "\n".join(lines)

    # Count by category without explicit "by"
    if cat_col and re.search(r"\bbreakdown\b|\bdistribution\b|\bsplit\b", q):
        ranked = _group_count(rows, cat_col)
        lines = [f"- **{name}**: {cnt}" for name, cnt in ranked[:8]]
        return f"Count by {_human(cat_col)}:\n" + "\n".join(lines)

    return None


def try_compute_answer(defn: Dict[str, Any], question: str) -> Optional[str]:
    """
    Answer countable / aggregatable questions directly from source rows.
    Returns None when the question should fall through to LLM + RAG context.
    """
    rows = _source_rows(defn)
    if not rows or not (question or "").strip():
        return None

    ticket = _try_ticket_answer(defn, rows, question)
    if ticket:
        return ticket

    return _try_generic_answer(rows, question, profile=_profile(defn))


def enrich_rag_with_query_context(defn: Dict[str, Any], question: str) -> str:
    """Optional snippet appended to RAG when we can compute aggregates from source."""
    answer = try_compute_answer(defn, question)
    if not answer:
        return ""
    return f"COMPUTED FROM UPLOADED ROWS (authoritative):\n{answer}"
