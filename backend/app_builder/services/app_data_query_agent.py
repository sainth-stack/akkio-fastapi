"""Compute answers from uploaded source rows (pandas) before generic RAG chat."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from app_builder.services.operational_metrics_compute import _num
from app_builder.services.prompt_source_upload import SOURCE_KEY


def _source_rows(defn: Dict[str, Any]) -> List[Dict[str, Any]]:
    bag = defn.get("data") if isinstance(defn.get("data"), dict) else {}
    rows = bag.get(SOURCE_KEY)
    if isinstance(rows, list) and rows:
        return [r for r in rows if isinstance(r, dict)]
    for key, val in bag.items():
        if str(key).startswith("source_") and isinstance(val, list) and val and isinstance(val[0], dict):
            return val
    return []


def _measure_fields(rows: List[Dict[str, Any]]) -> List[str]:
    if not rows:
        return []
    sample = rows[0]
    out: List[str] = []
    for key, val in sample.items():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            out.append(str(key))
        elif _num(val) is not None:
            out.append(str(key))
    prefer = (
        "annual_spend_inr_lakh",
        "spend",
        "order_value",
        "quantity_on_hand",
        "on_time_delivery_pct",
        "defect_rate_pct",
    )
    ordered = [f for f in prefer if f in out]
    ordered.extend(f for f in out if f not in ordered)
    return ordered


def _fmt_num(n: float, field: str = "") -> str:
    if "pct" in field or "rate" in field or "percent" in field:
        return f"{n:.1f}%"
    if "inr_lakh" in field or field == "spend":
        if abs(n) >= 100:
            return f"₹{n / 100:.2f} Cr" if n >= 10000 else f"₹{n:,.0f} L"
        return f"₹{n:,.1f} L"
    if abs(n) >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if abs(n) >= 1_000:
        return f"{n:,.0f}"
    return f"{n:,.2f}"


def _run_group_agg(
    df: Any,
    *,
    by: str,
    measure: str,
    op: str,
) -> List[Tuple[str, float]]:
    if by not in df.columns or measure not in df.columns:
        return []
    g = df.groupby(by, dropna=False)[measure]
    if op == "sum":
        s = g.sum()
    elif op == "mean":
        s = g.mean()
    else:
        s = g.count()
    rows: List[Tuple[str, float]] = []
    for idx, val in s.items():
        num = _num(val)
        if num is None:
            continue
        rows.append((str(idx), float(num)))
    rows.sort(key=lambda x: x[1], reverse=True)
    return rows


def try_compute_answer(defn: Dict[str, Any], question: str) -> Optional[str]:
    """
    Answer countable / aggregatable questions directly from source rows.
    Returns None when the question should fall through to LLM + RAG context.
    """
    rows = _source_rows(defn)
    if not rows or not (question or "").strip():
        return None

    q = (question or "").lower()
    measures = _measure_fields(rows)
    spend_field = next(
        (f for f in measures if f in ("annual_spend_inr_lakh", "spend", "order_value", "amount")),
        measures[0] if measures else "",
    )
    cols = set(rows[0].keys()) if rows else set()

    def _is_ticket_dataset() -> bool:
        meta = defn.get("meta") if isinstance(defn.get("meta"), dict) else {}
        profile = meta.get("dataProfile") if isinstance(meta.get("dataProfile"), dict) else {}
        if str(profile.get("blueprint") or "") == "support_tickets":
            return True
        return "ticket_id" in cols and ("status" in cols or "priority" in cols)

    if _is_ticket_dataset():
        from app_builder.services.ticket_analytics import _count_by_field, support_ticket_kpis

        meta = defn.get("meta") if isinstance(defn.get("meta"), dict) else {}
        profile = meta.get("dataProfile") if isinstance(meta.get("dataProfile"), dict) else {}
        kpis = support_ticket_kpis(rows, profile)

        tid_match = re.search(r"\b(vls-\d+)\b", q, re.I)
        if tid_match:
            want = tid_match.group(1).upper()
            row = next(
                (r for r in rows if str(r.get("ticket_id") or "").upper() == want),
                None,
            )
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
            n = sum(
                1
                for r in rows
                if str(r.get("assigned_agent") or "").strip().lower() == named_agent
            )
            if re.search(r"\bopen\b|\bin.?progress\b|\bassigned\b|\bunassigned\b|\bwaiting\b", q):
                open_st = {
                    "open",
                    "assigned",
                    "in_progress",
                    "unassigned",
                    "waiting_for_requester",
                }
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
                and str(r.get("status") or "").lower().replace(" ", "_")
                not in ("closed", "resolved")
            )
            return f"**{n}** open `wifi_network` tickets."

        if re.search(r"\bhow many\b|\bcount\b|\bnumber of\b", q) and re.search(
            r"\bticket", q
        ):
            return f"Total tickets in your upload: **{kpis.get('total_tickets', str(len(rows)))}**."

    def _high_risk_count() -> int:
        return sum(1 for r in rows if "high" in str(r.get("risk_level") or r.get("risk") or "").lower())

    if re.search(r"\bhow many\b|\bcount\b|\bnumber of\b", q) and re.search(r"\bvendor|supplier|record|row|sku", q):
        if re.search(r"\bhigh.?risk|risk", q) and "risk_level" in cols:
            n = _high_risk_count()
            return f"There are **{n}** high-risk vendors in your uploaded data."
        col = "vendor_id" if "vendor_id" in cols else "vendor_name" if "vendor_name" in cols else None
        if col:
            n = len({str(r.get(col) or "") for r in rows if str(r.get(col) or "").strip()})
            return f"Your dataset has **{n}** vendors ({col})."
        return f"Your uploaded sheet has **{len(rows)}** rows."

    if re.search(r"\bhigh.?risk", q) and "risk_level" in cols:
        high = [r for r in rows if "high" in str(r.get("risk_level") or "").lower()]
        names = []
        for c in ("vendor_name", "vendor", "name"):
            if c in cols:
                names = [str(r.get(c) or "") for r in high if str(r.get(c) or "").strip()][:8]
                break
        if names:
            suffix = f" ({len(high)} total)." if len(high) > len(names) else "."
            return "High-risk vendors: " + ", ".join(names) + suffix
        return f"**{len(high)}** vendors are marked high risk."

    if re.search(r"\btotal\b.*\bspend\b|\bspend\b.*\btotal\b", q) and spend_field:
        total = sum(_num(r.get(spend_field)) or 0 for r in rows)
        return f"Total {spend_field.replace('_', ' ')} across all rows: **{_fmt_num(total, spend_field)}**."

    if re.search(r"\bon.?time\b|delivery", q):
        field = next((f for f in measures if "on_time" in f or "delivery" in f), "")
        if field:
            vals = [_num(r.get(field)) for r in rows]
            nums = [v for v in vals if v is not None]
            if nums:
                return f"Average **{field.replace('_', ' ')}**: **{_fmt_num(sum(nums) / len(nums), field)}**."

    label_col = next(
        (c for c in ("vendor_name", "vendor", "sku", "product_name", "name") if c in cols),
        None,
    )

    def _group_sum(by: str, measure: str) -> List[Tuple[str, float]]:
        acc: Dict[str, float] = {}
        for r in rows:
            key = str(r.get(by) or "—")
            acc[key] = acc.get(key, 0.0) + (_num(r.get(measure)) or 0)
        return sorted(acc.items(), key=lambda x: x[1], reverse=True)

    if label_col and spend_field and re.search(r"\btop\b|\bhighest\b|\bmost\b|\blargest\b", q):
        ranked = _group_sum(label_col, spend_field)
        if ranked:
            lines = [f"- **{name}**: {_fmt_num(val, spend_field)}" for name, val in ranked[:5]]
            return "Top by " + spend_field.replace("_", " ") + ":\n" + "\n".join(lines)

    if label_col and spend_field and re.search(r"\bby\b|\bbreakdown\b|\bcompare\b", q):
        ranked = _group_sum(label_col, spend_field)
        if len(ranked) >= 2:
            lines = [f"- **{name}**: {_fmt_num(val, spend_field)}" for name, val in ranked[:8]]
            return spend_field.replace("_", " ").title() + " by " + label_col.replace("_", " ") + ":\n" + "\n".join(lines)

    return None


def enrich_rag_with_query_context(defn: Dict[str, Any], question: str) -> str:
    """Optional snippet appended to RAG when we can compute aggregates from source."""
    answer = try_compute_answer(defn, question)
    if not answer:
        return ""
    return f"COMPUTED FROM UPLOADED ROWS (authoritative):\n{answer}"