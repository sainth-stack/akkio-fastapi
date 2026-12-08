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