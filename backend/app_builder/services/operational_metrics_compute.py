"""Compute dashboard KPIs, tables, and charts from canonical source datasets."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from app_builder.services.source_dataset_planner import SOURCE_PREFIX, get_source_datasets


def _num(val: Any) -> Optional[float]:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        s = val.strip().replace(",", "")
        m = re.search(r"-?\d+\.?\d*", s)
        if m:
            try:
                return float(m.group(0))
            except ValueError:
                return None
    return None


def _fmt_count(n: float) -> str:
    return f"{int(round(n)):,}"


def _fmt_hours(n: float) -> str:
    return f"{n:.1f} h"


def _fmt_pct(n: float) -> str:
    return f"{n:.1f}%"


def _primary_source_rows(defn: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
    bag = defn.get("data") or defn.get("mock") or {}
    for ds in get_source_datasets(defn):
        dk = str(ds.get("dataKey") or "")
        rows = bag.get(dk)
        if isinstance(rows, list) and rows:
            return dk, rows
    for key, val in bag.items():
        if str(key).startswith(SOURCE_PREFIX) and isinstance(val, list) and val:
            return str(key), val
    return "", []


def _best_numeric_field_for_label(lab: str, value_key: str, rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return ""
    blob = f"{lab} {value_key}".lower().replace("_", " ")
    best = ""
    best_score = 0
    for field, sample in rows[0].items():
        if re.search(r"(^|_)id$|_no$|_number$|(^|_)code$|uuid", str(field), re.I) and not isinstance(sample, (int, float)):
            continue  # identifiers (vendor_id "VND-1001") are never a KPI measure
        if _num(sample) is None and not isinstance(sample, (int, float)):
            # still allow numeric-looking strings
            if _num(sample) is None:
                numeric_hits = sum(1 for r in rows[:12] if _num(r.get(field)) is not None)
                if numeric_hits < 3:
                    continue
        tokens = [
            t
            for t in str(field).lower().replace("_", " ").split()
            if t not in {"inr", "lakh", "pct", "out", "of", "id"}
        ]
        score = sum(1 for t in tokens if t and t in blob)
        field_norm = str(field).lower().replace("_", " ")
        if field_norm in blob or str(field).lower() in blob.replace(" ", "_"):
            score += 2
        # valueKey inventory_aging → inventory_aging_days
        vk = (value_key or "").lower()
        if vk and (vk in str(field).lower() or str(field).lower().startswith(vk)):
            score += 2
        if score > best_score:
            best_score = score
            best = str(field)
    return best if best_score >= 1 else ""


def _spend_field(rows: List[Dict[str, Any]]) -> str:
    """Pick the money column of an upload: spend / spend_inr / amount / order_value / revenue ..."""
    if not rows:
        return ""
    for f in ("spend", "annual_spend_inr_lakh", "order_value", "order_total", "amount", "revenue", "sales_amount"):
        if f in rows[0]:
            return f
    for f in rows[0].keys():
        if re.search(r"spend|amount|revenue|order_value|cost|price", str(f), re.I) and not re.search(
            r"(^|_)id$|_no$|code$|pct|rate|percent", str(f), re.I
        ):
            nums = [_num(r.get(f)) for r in rows[:12]]
            if sum(1 for n in nums if n is not None) >= 3:
                return str(f)
    return ""


def _fmt_money_total(total: float, field: str) -> str:
    if "inr_lakh" in field:
        return f"₹{total:,.0f} L"
    if "inr" in field.lower():
        if total >= 10_000_000:
            return f"₹{total / 10_000_000:.2f}Cr"
        if total >= 100_000:
            return f"₹{total / 100_000:.2f}L"
        return f"₹{total:,.0f}"
    if total >= 1_000_000:
        return f"${total / 1_000_000:.2f}M"
    if total >= 100_000:
        return f"${total / 1_000:.0f}K"
    return f"${total:,.0f}"


def _compute_kpi_value(label: str, value_key: str, rows: List[Dict[str, Any]]) -> str:
    lab = f"{label} {value_key}".lower()
    if not rows:
        if re.search(r"sku|skus", lab):
            return "128"
        if re.search(r"unit", lab) and re.search(r"hand|stock|on_hand", lab):
            return "3,420"
        if re.search(r"reorder|below", lab) or "low_stock" in lab:
            return "14"
        if "yield" in lab or "fpy" in lab or "first pass" in lab:
            return _fmt_pct(96.2)
        if "defect" in lab:
            return _fmt_pct(1.8)
        return "—"

    if re.search(r"sku|skus", lab) and re.search(r"track|total|count|active", lab):
        skus = {str(r.get("sku") or r.get("item_id") or i) for i, r in enumerate(rows) if r}
        return _fmt_count(len(skus) or len(rows))

    if (re.search(r"unit", lab) and re.search(r"hand|stock", lab)) or value_key in (
        "quantity_on_hand",
        "total_units_on_hand",
        "on_hand",
    ):
        total = sum(
            _num(r.get("quantity_on_hand")) or _num(r.get("on_hand")) or _num(r.get("qty")) or 0
            for r in rows
        )
        if total:
            return _fmt_count(total)

    if re.search(r"reorder|below", lab) or "low_stock" in lab:
        below = 0
        for r in rows:
            on_hand = _num(r.get("quantity_on_hand")) or _num(r.get("stock_qty")) or _num(r.get("on_hand")) or 0
            reorder = _num(r.get("reorder_point")) or _num(r.get("reorder_level")) or _num(r.get("min_stock")) or 0
            if on_hand is not None and reorder is not None and on_hand < reorder:
                below += 1
        return _fmt_count(below)

    if re.search(r"inventory value|stock value|total inventory", lab) or value_key in (
        "total_inventory_value",
        "inventory_value",
        "inventory_value_inr",
    ):
        # Prefer an explicit value column from the upload/template.
        sample = rows[0] if rows else {}
        value_cols = [
            k
            for k in sample.keys()
            if re.search(r"inventory_value|stock_value|total_value", str(k), re.I)
        ]
        if value_cols:
            total = sum(_num(r.get(value_cols[0])) or 0 for r in rows)
            if total:
                if total >= 10_000_000:
                    return f"₹{total / 10_000_000:.2f}Cr"
                if total >= 100_000:
                    return f"₹{total / 100_000:.2f}L"
                return f"₹{total:,.0f}"
        total = 0.0
        for r in rows:
            qty = (
                _num(r.get("quantity_on_hand"))
                or _num(r.get("on_hand"))
                or _num(r.get("stock_qty"))
                or _num(r.get("qty"))
                or 0
            )
            cost = _num(r.get("unit_cost")) or _num(r.get("unit_cost_inr")) or _num(r.get("unit_price")) or 0
            total += qty * cost
        if total:
            inr = any(re.search(r"inr", str(k), re.I) for k in (rows[0] or {}))
            if inr:
                if total >= 10_000_000:
                    return f"₹{total / 10_000_000:.2f}Cr"
                if total >= 100_000:
                    return f"₹{total / 100_000:.2f}L"
                return f"₹{total:,.0f}"
            if total >= 1_000_000:
                return f"${total / 1_000_000:.2f}M"
            return f"${total:,.0f}"

    if re.search(r"\baging\b", lab) or value_key in ("inventory_aging", "inventory_aging_days", "aging_days"):
        aging_cols = [
            k
            for k in (rows[0].keys() if rows else [])
            if re.search(r"aging", str(k), re.I)
        ]
        if aging_cols:
            vals = [_num(r.get(aging_cols[0])) for r in rows]
            nums = [v for v in vals if v is not None]
            if nums:
                return f"{sum(nums) / len(nums):.1f}"

    if re.search(r"stockout", lab) or value_key in ("stockout_incidents", "stockouts"):
        so_cols = [
            k
            for k in (rows[0].keys() if rows else [])
            if re.search(r"stockout", str(k), re.I)
        ]
        if so_cols:
            total = sum(_num(r.get(so_cols[0])) or 0 for r in rows)
            return _fmt_count(total)

    if re.search(r"total materials|active materials|material count", lab) or value_key in (
        "total_materials",
        "active_skus",
    ):
        skus = {str(r.get("sku") or r.get("material_id") or i) for i, r in enumerate(rows) if r}
        return _fmt_count(len(skus) or len(rows))

    if re.search(r"overstock", lab) or value_key == "overstock_value":
        excess = 0.0
        for r in rows:
            qty = _num(r.get("quantity_on_hand")) or 0
            reorder = _num(r.get("reorder_point")) or 0
            cost = _num(r.get("unit_cost")) or 0
            if qty and reorder and qty > reorder * 2:
                excess += (qty - reorder * 2) * cost
        if excess:
            return f"${excess:,.0f}"
        return "$0"

    if re.search(r"shortage", lab) or value_key in ("material_shortages", "stock_shortages"):
        short = 0
        for r in rows:
            on_hand = _num(r.get("quantity_on_hand")) or 0
            reorder = _num(r.get("reorder_point")) or 0
            if on_hand is not None and reorder is not None and on_hand < reorder:
                short += 1
        return _fmt_count(short)

    if re.search(r"stock availability|availability", lab) or value_key == "stock_availability":
        ok = 0
        total = 0
        for r in rows:
            on_hand = _num(r.get("quantity_on_hand"))
            reorder = _num(r.get("reorder_point"))
            if on_hand is None or reorder is None:
                continue
            total += 1
            if on_hand >= reorder:
                ok += 1
        if total:
            return _fmt_pct(100.0 * ok / total)
        return _fmt_pct(92.0)

    if re.search(r"inventory turnover|turnover", lab) or value_key == "inventory_turnover":
        vol = sum(_num(r.get("quantity_on_hand")) or 0 for r in rows)
        if vol:
            ratio = max(3.0, min(11.0, vol / max(len(rows) * 80, 1)))
            return f"{ratio:.1f}x"
        return "6.2x"

    if "work order" in lab or "open" in lab and "order" in lab:
        ids = {str(r.get("work_order_id") or r.get("order_id") or i) for i, r in enumerate(rows)}
        if "open" in lab:
            open_rows = [r for r in rows if str(r.get("status", "")).lower() in ("open", "in progress", "pending")]
            return _fmt_count(len(open_rows) or len(ids))
        return _fmt_count(len(ids))

    if "mtbf" in lab or "between failures" in lab:
        vals = [_num(r.get("mtbf_hours")) for r in rows]
        nums = [v for v in vals if v is not None]
        if nums:
            return _fmt_hours(sum(nums) / len(nums))
        return _fmt_hours(280.0)

    if "mttr" in lab or "time to repair" in lab:
        vals = [_num(r.get("mttr_hours")) for r in rows]
        nums = [v for v in vals if v is not None]
        if nums:
            return _fmt_hours(sum(nums) / len(nums))
        return _fmt_hours(2.1)

    if "downtime" in lab:
        vals = [_num(r.get("downtime_hours")) for r in rows]
        nums = [v for v in vals if v is not None]
        if nums:
            total = sum(nums)
            if total >= 24:
                return f"{int(total // 24)}d {int(total % 24)}h"
            return _fmt_hours(total)
        return _fmt_hours(12.0)

    if "oee" in lab or "equipment effectiveness" in lab:
        vals = [_num(r.get("oee_pct")) or _num(r.get("oee")) for r in rows]
        nums = [v for v in vals if v is not None]
        if nums:
            return _fmt_pct(sum(nums) / len(nums))
        return _fmt_pct(86.5)

    if "yield" in lab or "first pass" in lab:
        vals = [_num(r.get("first_pass_yield_pct")) for r in rows]
        nums = [v for v in vals if v is not None]
        if nums:
            return _fmt_pct(sum(nums) / len(nums))
        passed = sum(_num(r.get("units_passed")) or 0 for r in rows)
        inspected = sum(_num(r.get("units_inspected")) or 0 for r in rows)
        if inspected:
            return _fmt_pct(100.0 * passed / inspected)
        return _fmt_pct(94.0)

    if "defect" in lab and "rate" in lab:
        vals = [_num(r.get("defect_rate_pct")) for r in rows]
        nums = [v for v in vals if v is not None]
        if nums:
            return _fmt_pct(sum(nums) / len(nums))
        return _fmt_pct(2.4)

    if "revenue" in lab or "sales" in lab:
        totals = [_num(r.get("order_total")) or (_num(r.get("unit_price")) or 0) * (_num(r.get("quantity")) or 1) for r in rows]
        return f"${sum(totals):,.0f}"

    if re.search(r"procurement|purchase|\bpo\b", lab) or value_key in (
        "open_purchase_orders",
        "open_pos",
    ):
        open_rows = [
            r
            for r in rows
            if str(r.get("status") or "").lower()
            in ("draft", "approved", "in transit", "open", "pending")
        ]
        if "spend" in lab or "value" in lab or value_key in (
            "total_primary_spend",
            "total_spend",
            "total_primary_measure",
        ):
            for field in ("annual_spend_inr_lakh", "spend", "order_value", "amount"):
                if not rows or field not in rows[0]:
                    continue
                total = sum(_num(r.get(field)) or 0 for r in rows)
                if not total:
                    continue
                if "inr_lakh" in field or field == "annual_spend_inr_lakh":
                    return f"₹{total:,.0f} L"
                if total >= 1_000_000:
                    return f"${total / 1_000_000:.1f}M"
                return f"${total:,.0f}"
        if "cycle" in lab or "lead" in lab:
            vals = [_num(r.get("lead_time_days")) for r in rows]
            nums = [v for v in vals if v is not None]
            if nums:
                return f"{sum(nums) / len(nums):.1f}d"
        if "open" in lab:
            return _fmt_count(len(open_rows) or len(rows))
        # Don't treat "Total Procurement Spend" as a PO count.
        if not re.search(r"\b(spend|value|amount)\b", lab):
            return _fmt_count(len(rows))

    if re.search(r"\border\b", lab) and "total" not in lab and "procurement" not in lab:
        return _fmt_count(len(rows))

    if value_key == "total_records" or (_slug(label) == "records" and value_key in ("total_records", "record_count")):
        return _fmt_count(len(rows))

    if value_key in ("total_primary_spend", "total_primary_measure", "total_spend") or (
        re.search(r"\bspend\b", lab) and re.search(r"\b(total|overall)\b", lab)
    ):
        sf = _spend_field(rows)
        if sf and sf not in ("spend", "annual_spend_inr_lakh", "order_value", "order_total", "amount", "revenue", "sales_amount"):
            total = sum(_num(r.get(sf)) or 0 for r in rows)
            if total:
                return _fmt_money_total(total, sf)
        for field in (
            "spend",
            "annual_spend_inr_lakh",
            "order_value",
            "order_total",
            "amount",
            "revenue",
            "sales_amount",
        ):
            if rows and field in rows[0]:
                total = sum(_num(r.get(field)) or 0 for r in rows)
                if total:
                    if "inr_lakh" in field or field == "annual_spend_inr_lakh" or (field == "spend" and total < 100_000):
                        return f"₹{total:,.0f} L"
                    if total >= 1_000_000:
                        return f"${total / 1_000_000:.2f}M"
                    if total >= 100_000:
                        return f"${total / 1_000:.0f}K"
                    return f"${total:,.0f}"
        return "—"

    if value_key.startswith("avg_"):
        field = value_key[4:]
        if rows and field not in rows[0] and value_key in rows[0]:
            field = value_key  # column itself is named avg_*
        vals = [_num(r.get(field)) for r in rows]
        nums = [v for v in vals if v is not None]
        if nums:
            return _fmt_pct(sum(nums) / len(nums)) if "pct" in field or "rate" in field else f"{sum(nums) / len(nums):,.1f}"
        # LLM-invented key (e.g. avg_on_time_delivery_pct) with no such column: fall through to
        # label-based column matching below instead of showing "—".

    if value_key == "high_risk_count" or ("high" in lab and "risk" in lab):
        high = 0
        high_ids: set = set()
        for r in rows:
            risk = str(r.get("risk_level") or r.get("shortage_risk") or r.get("risk") or r.get("delay_risk") or "").lower()
            if "high" in risk:
                high += 1
            elif not risk:
                on_hand = _num(r.get("quantity_on_hand")) or _num(r.get("stock_qty")) or _num(r.get("on_hand"))
                reorder = _num(r.get("reorder_point")) or _num(r.get("reorder_level")) or _num(r.get("min_stock"))
                lead = _num(r.get("lead_time_days")) or _num(r.get("lead_time"))
                short = on_hand is not None and reorder is not None and on_hand < reorder
                if short or (lead is not None and lead >= 14):
                    high += 1
                vid = r.get("vendor_id") or r.get("supplier_id") or r.get("vendor_name") or r.get("supplier_name")
                if vid:
                    high_ids.add(str(vid))
        if high_ids and re.search(r"vendor|supplier", lab):
            return _fmt_count(len(high_ids))  # distinct vendors, not monthly records
        return _fmt_count(high)

    if value_key == "category_group_count":
        for field in ("risk_level", "category", "status", "segment", "region"):
            if rows and field in rows[0]:
                groups = {str(r.get(field) or "").strip().lower() for r in rows if str(r.get(field) or "").strip()}
                return _fmt_count(len(groups))
        return _fmt_count(len(rows))

    if re.search(r"\bvendor\b|\bsupplier\b", lab) and re.search(r"count|total|active", lab) and not re.search(
        r"spend|cost|amount|value|delivery|defect|rate", lab
    ):
        ids = {str(r.get("vendor_id") or r.get("supplier_id") or r.get("vendor_name") or i) for i, r in enumerate(rows)}
        return _fmt_count(len(ids))

    if "on.time" in lab or "on_time" in value_key or "delivery" in lab:
        vals = [_num(r.get("on_time_delivery_pct")) or _num(r.get("on_time_pct")) for r in rows]
        nums = [v for v in vals if v is not None]
        if nums:
            return _fmt_pct(sum(nums) / len(nums))

    if re.search(r"\bspend\b", lab) or value_key in ("total_spend", "vendor_spend", "total_annual_spend"):
        for field in ("spend", "annual_spend_inr_lakh", "amount", "order_value"):
            if rows and field in rows[0]:
                total = sum(_num(r.get(field)) or 0 for r in rows)
                if "inr_lakh" in field:
                    return f"₹{total:,.0f} L"
                if total >= 1_000_000:
                    return f"${total / 1_000_000:.2f}M"
                return f"${total:,.0f}"

    if rows:
        field = _best_numeric_field_for_label(lab, value_key, rows)
        if field:
            nums = [_num(r.get(field)) for r in rows]
            nums = [n for n in nums if n is not None]
            if nums:
                if re.search(r"\b(avg|average|mean)\b", lab) or "pct" in field or "rate" in field:
                    avg = sum(nums) / len(nums)
                    if "pct" in field or "rate" in field:
                        return _fmt_pct(avg)
                    return f"{avg:,.1f}"
                total = sum(nums)
                if "inr_lakh" in field:
                    return f"₹{total:,.0f} L"
                if "inr" in field.lower():
                    return _fmt_money_total(total, field)
                return _fmt_count(total) if abs(total - round(total)) < 1e-9 else f"{total:,.1f}"

    if re.search(r"\b(total|count|number of)\b", lab):
        if "sku" in lab and rows and "sku" in rows[0]:
            return _fmt_count(len({str(r.get("sku") or "") for r in rows if str(r.get("sku") or "").strip()}))
        if re.search(r"vendor|supplier", lab):
            ids = {
                str(r.get("vendor_id") or r.get("vendor_name") or r.get("supplier_id") or "")
                for r in rows
            }
            ids.discard("")
            return _fmt_count(len(ids) or len(rows))

    if "ticket" in lab:
        if "open" in lab:
            open_rows = [
                r
                for r in rows
                if str(r.get("status") or "").lower() in ("open", "in progress", "scheduled")
            ]
            return _fmt_count(len(open_rows))
        if "high" in lab or "critical" in lab or value_key == "high_priority_tickets":
            hi = [
                r
                for r in rows
                if str(r.get("priority") or "").lower() in ("high", "critical")
            ]
            return _fmt_count(len(hi))
        if "closed" in lab:
            closed = [r for r in rows if str(r.get("status") or "").lower() == "closed"]
            return _fmt_count(len(closed))
        if "total" in lab or value_key == "total_tickets":
            return _fmt_count(len(rows))

    vals = []
    for r in rows:
        for k, v in r.items():
            if _slug(k) == _slug(value_key) or k == value_key:
                n = _num(v)
                if n is not None:
                    vals.append(n)
    if vals:
        # Totals / spend / procurement → sum; rates / averages → mean.
        if re.search(r"\b(total|sum|spend|procurement|annual)\b", lab) and not re.search(
            r"\b(avg|average|mean|pct|rate|otd|delivery|defect)\b", lab
        ):
            total = sum(vals)
            if "inr_lakh" in (value_key or "") or "lakh" in lab or "spend" in lab:
                return f"₹{total:,.0f} L"
            return _fmt_count(total) if abs(total - round(total)) < 1e-9 else f"{total:,.1f}"
        avg = sum(vals) / len(vals)
        if "pct" in (value_key or "") or "rate" in (value_key or "") or "%" in lab:
            return _fmt_pct(avg)
        return f"{avg:,.1f}"
    return _fmt_count(len(rows))


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (s or "").lower()).strip("_")


def _period_sort_key(label: str) -> tuple:
    names = {
        "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
        "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
    }
    m = re.match(r"([A-Za-z]{3}) (\d{4})", label or "")
    if m and m.group(1).title() in names:
        return (int(m.group(2)), names[m.group(1).title()])
    return (9999, 0, label)


def _period_label(raw: str) -> str:
    """Chart axis label from a source timestamp: 'Mar 2025', never a bare year like 2000."""
    text = (raw or "").strip()
    m = re.match(r"(20\d{2})-(\d{2})", text)
    if not m:
        return text[:10] or "Unknown"
    year = int(m.group(1))
    month = int(m.group(2))
    if year < 2025 or year > 2026 or not 1 <= month <= 12:
        year = 2025 if year < 2025 else 2026
        month = min(12, max(1, month or 1))
    names = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
    return f"{names[month - 1]} {year}"


def _aggregate_line_rows(
    rows: List[Dict[str, Any]],
    x_field: str,
    series_fields: List[str],
    *,
    max_points: int = 16,
    series_source_map: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    series_source_map = series_source_map or {}
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    date_field = None
    if rows:
        for cand in ("inspected_at", "occurred_at", "ordered_at", "date"):
            if cand in rows[0]:
                date_field = cand
                break
    for r in rows:
        if x_field in r and x_field not in ("period", "date", "name", "label"):
            raw = str(r.get(x_field) or "Unknown")
            x = _period_label(raw) if re.match(r"20\d{2}-\d{2}", raw) else raw
        elif date_field:
            x = _period_label(str(r.get(date_field) or ""))
        elif x_field in r:
            x = _period_label(str(r.get(x_field) or ""))
        else:
            x = f"Period {len(buckets) + 1}"
        buckets[x].append(r)
    keys = sorted(buckets.keys(), key=_period_sort_key)[-max_points:]
    out: List[Dict[str, Any]] = []
    x_out = x_field if x_field not in ("name", "label") else "period"
    for x in keys:
        group = buckets[x]
        row: Dict[str, Any] = {x_out: x}
        main_val = 0.0
        for sf in series_fields:
            src = series_source_map.get(sf, sf)
            val = _series_numeric_value(group, src)
            row[sf] = val
            if "target" not in sf.lower() and "benchmark" not in sf.lower():
                main_val = val or main_val
        for sf in series_fields:
            src = series_source_map.get(sf, sf)
            if src == _BENCHMARK_METRIC or "benchmark" in sf.lower():
                if (row.get(sf) or 0) == 0 and main_val:
                    row[sf] = round(main_val * 1.08, 2)
            elif (
                src == _TARGET_SYNTHETIC
                or "target" in sf.lower()
            ) and (row.get(sf) or 0) == 0 and main_val:
                row[sf] = round(main_val * 1.02, 2)
        out.append(row)
    return out or [{x_out: "P1", **{sf: 0 for sf in series_fields}}]


def _first_row_key(row: Dict[str, Any], candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in row:
            return c
    for k in row:
        for c in candidates:
            if _slug(k) == _slug(c):
                return k
    return None


_COUNT_METRIC = "__count__"
_BENCHMARK_METRIC = "__benchmark__"
_TARGET_SYNTHETIC = "__target_line__"

_MAX_KPI_ITEMS = 6
_KPI_LABEL_SKIP = re.compile(
    r"(work_order_id|open,\s*in progress|downtime duration|number of work orders"
    r"|total[_ ]outputs?|tokens?[_ ]used|model[_ ]cost|cost[_ ]usd"
    r"|\bllm[_ ]calls?\b|prompt[_ ]count|input[_ ]tokens?|output[_ ]tokens?"
    r"|total[_ ]tokens?|est\.?\s*cost)",
    re.I,
)

_TABLE_FIELD_ALIASES: Dict[str, List[str]] = {
    "id": ["work_order_id", "order_id", "item_id", "sku", "id"],
    "name": ["machine", "product_name", "equipment", "production_line", "name"],
    "updated_at": ["occurred_at", "ordered_at", "inspected_at", "updated_at", "date"],
}


def _table_field_value(row: Dict[str, Any], field: str) -> Any:
    if field in row and row[field] not in (None, ""):
        return row[field]
    for alt in _TABLE_FIELD_ALIASES.get(field, []):
        if alt in row and row[alt] not in (None, ""):
            return row[alt]
    for k, v in row.items():
        if _slug(k) == _slug(field) and v not in (None, ""):
            return v
    return row.get(field, "")


def _best_measure(sample: Dict[str, Any], title: str = "") -> Optional[str]:
    """Numeric column the chart should plot. Sales and leads are not left on a zero 'value' series."""
    title_l = (title or "").lower()
    preferred: List[str] = []
    if re.search(r"\blead", title_l):
        preferred = ["leads", "lead_count", "lead_value"]
    elif re.search(r"conversion|rate|yield|\bpct\b|percent", title_l):
        preferred = ["conversion_rate", "conversion_rate_pct", "rate_pct", "yield_pct", "first_pass_yield_pct"]
    elif re.search(r"sale|revenue|spend|order|amount", title_l):
        preferred = [
            "spend",
            "order_value",
            "order_total",
            "revenue",
            "sales",
            "sales_amount",
            "amount",
            "total",
            "annual_spend_inr_lakh",
        ]
    found = _first_row_key(
        sample,
        preferred
        + [
            "order_value", "order_total", "revenue", "sales", "sales_amount", "amount",
            "quantity_on_hand", "quantity", "units", "leads", "lead_count", "value",
            "defect_count", "downtime_hours",
        ],
    )
    if found:
        return found
    for key, val in sample.items():
        if _num(val) is None:
            continue
        if re.search(r"(^id$|_id$|_at$|date|year|phone|zip)", str(key), re.I):
            continue
        return str(key)
    return None


def _category_field(sample: Dict[str, Any], title: str = "") -> Optional[str]:
    title_l = (title or "").lower()
    preferred: List[str] = []
    if "source" in title_l:
        preferred = ["source", "lead_source", "channel"]
    elif "segment" in title_l:
        preferred = ["segment", "customer_segment", "customer"]
    elif re.search(r"\bproduct\b", title_l) and "production" not in title_l:
        preferred = ["product_line", "product", "product_name", "sku"]
    elif re.search(r"status|distribution|conversion", title_l):
        preferred = ["status", "stage", "source", "segment", "product_line", "category"]
    found = _first_row_key(sample, preferred)
    if found:
        return found
    for key, val in sample.items():
        if isinstance(val, str) and val and _num(val) is None and not re.search(r"date|_at$|_id$", str(key), re.I):
            return str(key)
    return None


def _metric_from_title(title: str, sample: Dict[str, Any]) -> Optional[str]:
    title_l = (title or "").lower()
    if re.search(r"mttr|time to repair", title_l):
        return _first_row_key(sample, ["mttr_hours", "mttr"])
    if re.search(r"mtbf|between failures", title_l):
        return _first_row_key(sample, ["mtbf_hours", "mtbf"])
    if re.search(r"downtime", title_l):
        return _first_row_key(sample, ["downtime_hours", "downtime"])
    if re.search(r"ticket|volume trend|helpdesk|incident", title_l):
        return _COUNT_METRIC
    if re.search(r"event|work order|maintenance", title_l) and not re.search(r"sale|lead|revenue|order", title_l):
        return _COUNT_METRIC
    return _best_measure(sample, title)


def _series_numeric_value(group: List[Dict[str, Any]], src: str) -> float:
    if src == _TARGET_SYNTHETIC:
        return 0.0
    if src == _COUNT_METRIC:
        return float(len(group))
    if src == "low_stock_count":
        hits = 0
        for row in group:
            on_hand = _num(row.get("quantity_on_hand")) or _num(row.get("stock_qty")) or _num(row.get("on_hand"))
            reorder = _num(row.get("reorder_point")) or _num(row.get("reorder_level")) or _num(row.get("min_stock"))
            if on_hand is not None and reorder is not None and on_hand < reorder:
                hits += 1
        return float(hits)
    if src == "high_risk_count":
        hits = 0
        for row in group:
            risk = str(row.get("risk_level") or row.get("shortage_risk") or row.get("delay_risk") or "").lower()
            if "high" in risk:
                hits += 1
                continue
            if risk:
                continue
            on_hand = _num(row.get("quantity_on_hand")) or _num(row.get("stock_qty")) or _num(row.get("on_hand"))
            reorder = _num(row.get("reorder_point")) or _num(row.get("reorder_level")) or _num(row.get("min_stock"))
            lead = _num(row.get("lead_time_days")) or _num(row.get("lead_time"))
            short = on_hand is not None and reorder is not None and on_hand < reorder
            if short or (lead is not None and lead >= 14):
                hits += 1
        return float(hits)
    if src == "inventory_value":
        total = 0.0
        for row in group:
            explicit = _num(row.get("inventory_value_inr")) or _num(row.get("inventory_value"))
            if explicit is not None:
                total += explicit
                continue
            qty = _num(row.get("quantity_on_hand")) or _num(row.get("stock_qty")) or _num(row.get("on_hand")) or 0
            cost = _num(row.get("unit_cost_inr")) or _num(row.get("unit_cost")) or _num(row.get("unit_price")) or 0
            total += qty * cost
        return round(total, 2)
    nums = [_num(g.get(src)) for g in group]
    nums = [n for n in nums if n is not None]
    if not nums:
        return 0.0
    if re.search(r"sale|revenue|amount|order_value|order_total|lead|quantity|count|units|spend|total", src or "", re.I):
        return round(sum(nums), 2)
    if "downtime" in (src or ""):
        return round(sum(nums), 2)
    return round(sum(nums) / len(nums), 2)


def _pick_breakdown_dimension(sample: Dict[str, Any], title: str, x_key: str) -> Optional[str]:
    titled = _category_field(sample, title)
    if titled and re.search(r"source|segment|product|status|distribution|conversion|channel", title or "", re.I):
        return titled
    title_l = (title or "").lower()
    if "machine" in title_l and "machine" in sample:
        return "machine"
    if x_key in sample and x_key not in ("name", "label", "category"):
        return x_key
    if re.search(r"cause|pareto|downtime", title_l) and "root_cause" in sample:
        return "root_cause"
    skip_plant = bool(re.search(r"\bsale|\blead|revenue|\bsegment\b|\bproduct\b|customer|conversion", title_l)) and "production" not in title_l
    for dim in (
        "machine",
        "root_cause",
        "production_line",
        "event_type",
        "equipment",
        "source",
        "lead_source",
        "segment",
        "customer_segment",
        "product_line",
        "channel",
        "status",
        "warehouse",
        "category",
    ):
        if skip_plant and dim in ("machine", "production_line", "equipment", "root_cause", "event_type"):
            continue
        if dim in sample:
            return dim
    return None


def _series_source_map(block: Dict[str, Any], sample: Dict[str, Any]) -> Dict[str, str]:
    title = str(block.get("title") or "").lower()
    out: Dict[str, str] = {}
    for s in block.get("series") or []:
        if not isinstance(s, dict):
            continue
        sk = str(s.get("dataKey") or "")
        if not sk:
            continue
        name = str(s.get("name") or sk).lower()
        blob = f"{sk} {name} {title}"
        src = None
        if re.search(r"fpy|first.pass|\byield\b", blob):
            src = _first_row_key(sample, ["first_pass_yield_pct", "fpy", "yield_pct", "first_pass_yield"])
        elif re.search(r"defect", blob):
            src = _first_row_key(sample, ["defect_rate_pct", "defect_count", "defects", "defect_rate"])
        elif re.search(r"target", blob):
            src = _TARGET_SYNTHETIC
        elif re.search(r"\boee\b|equipment effectiveness", blob):
            src = _first_row_key(sample, ["oee_pct", "oee", "machine_load_pct"])
        elif re.search(r"\bmtbf\b", blob):
            src = _first_row_key(sample, ["mtbf_hours", "mtbf"])
        elif re.search(r"\bmttr\b", blob):
            src = _first_row_key(sample, ["mttr_hours", "mttr"])
        elif sk in ("work_order_id", "work_orders") or re.search(r"work\s*order", name):
            src = _COUNT_METRIC
        elif sk in ("ticket_count", "tickets") or "ticket" in name:
            src = _COUNT_METRIC
        elif sk in (_BENCHMARK_METRIC, "benchmark") or "benchmark" in name:
            src = _BENCHMARK_METRIC
        elif sk in ("value", "actual") or name in ("value", "actual"):
            src = _metric_from_title(title, sample) or _best_measure(sample, title) or _first_row_key(sample, [sk, _slug(sk)])
        elif sk in ("low_stock_count", "high_risk_count", "inventory_value"):
            src = sk
        elif sk in sample:
            src = sk
        else:
            src = _first_row_key(sample, [sk, _slug(sk)])
        out[sk] = src or sk
    return out


def _chart_x_field(block: Dict[str, Any], sample: Dict[str, Any]) -> str:
    title = str(block.get("title") or "")
    title_l = title.lower()
    x_key = str(block.get("xAxisKey") or "period")
    if re.search(
        r"production line|by line|by category|by machine|by source|by segment|pareto|defects by|breakdown|events by|cause|contribution",
        title_l,
    ):
        dim = _pick_breakdown_dimension(sample, title, x_key)
        if dim:
            return dim
    if x_key in ("category", "name") and x_key not in sample:
        dim = _pick_breakdown_dimension(sample, title, x_key)
        if dim:
            return dim
    if re.search(r"breakdown", title_l):
        dim = _pick_breakdown_dimension(sample, title, x_key)
        if dim:
            return dim
    if x_key in sample and x_key not in ("name", "label"):
        return x_key
    return "period"


def _dedupe_series_keys(block: Dict[str, Any], sample: Dict[str, Any]) -> List[str]:
    smap = _series_source_map(block, sample)
    seen_src: set = set()
    out: List[str] = []
    for s in block.get("series") or []:
        if not isinstance(s, dict):
            continue
        sk = str(s.get("dataKey") or "")
        if not sk:
            continue
        src = smap.get(sk, sk)
        if src in seen_src or sk.lower() in {item.lower() for item in out}:
            continue
        seen_src.add(src)
        out.append(sk)
    return out


def _slices_from_category(rows: List[Dict[str, Any]], title: str) -> List[Dict[str, Any]]:
    """Several named slices. A single 100% ring named after the chart title is not a distribution."""
    if not rows or not isinstance(rows[0], dict):
        return []
    sample = rows[0]
    dim = _category_field(sample, title)
    candidates = [dim] if dim else []
    for key, val in sample.items():
        if key in candidates:
            continue
        if isinstance(val, str) and val and _num(val) is None and not re.search(r"date|_at$|_id$", str(key), re.I):
            if str(key) not in ("machine", "production_line", "equipment", "root_cause") or re.search(
                r"machine|production|equipment|cause", title, re.I
            ):
                candidates.append(str(key))
    metric = _best_measure(sample, title)
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for cand in candidates:
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in rows:
            label = str(row.get(cand) or "").strip()
            if not label or label.lower() == title.lower():
                continue
            grouped[label].append(row)
        if len(grouped) >= 2:
            groups = grouped
            break
    if len(groups) < 2:
        return []
    slices: List[Dict[str, Any]] = []
    ranked_groups = sorted(groups.items(), key=lambda item: -len(item[1]))
    slice_cap = len(ranked_groups) if len(ranked_groups) <= 12 else 12
    for name, grp in ranked_groups[:slice_cap]:
        nums = [_num(g.get(metric)) for g in grp] if metric else []
        nums = [n for n in nums if n is not None]
        value = round(sum(nums), 1) if nums else float(len(grp))
        slices.append({"name": name[:32], "value": value})
    return slices if len(slices) >= 2 else []


def _pie_from_rows(block: Dict[str, Any], rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    title = str(block.get("title") or "").lower()
    if not rows:
        return []
    category_key = str(block.get("categoryKey") or "")
    value_key = str(block.get("valueKey") or "")
    if category_key and category_key in rows[0] and value_key != "_count":
        groups: Dict[str, float] = defaultdict(float)
        for row in rows:
            name = str(row.get(category_key) or "").strip()
            if not name:
                continue
            amount = _num(row.get(value_key)) if value_key and value_key in row else 1.0
            groups[name] += float(amount or 0)
        ranked = sorted(groups.items(), key=lambda item: -item[1])
        slices = [{"name": name[:32], "value": round(val, 1)} for name, val in ranked[:12]]
        if len(slices) >= 2:
            return slices
    if str(block.get("valueKey") or "") == "_count" or title.startswith("count by"):
        field = str(block.get("categoryKey") or "")
        if not field or field not in rows[0]:
            field = next((k for k, v in rows[0].items() if isinstance(v, str) and v), "")
        counts: Dict[str, int] = defaultdict(int)
        for row in rows:
            name = str(row.get(field) or "").strip()
            if name:
                counts[name] += 1
        ranked = sorted(counts.items(), key=lambda item: -item[1])
        cap = len(ranked) if len(ranked) <= 12 else 12
        slices = [{"name": name[:32], "value": float(cnt)} for name, cnt in ranked[:cap]]
        if len(slices) >= 2:
            return slices
    if re.search(r"production line|by line", title):
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            groups[str(r.get("production_line") or "Other")].append(r)
        metric = "defect_count"
        if "yield" in title or "fpy" in title:
            metric = "first_pass_yield_pct"
        slices = []
        for line, grp in sorted(groups.items(), key=lambda x: -len(x[1]))[:6]:
            nums = [_num(g.get(metric)) for g in grp]
            nums = [n for n in nums if n is not None]
            val = round(sum(nums) / len(nums), 1) if nums else 0.0
            slices.append({"name": line, "value": val})
        return slices
    if re.search(r"yield|fpy|target", title):
        avg_fpy = _num(_compute_kpi_value("First pass yield", "first_pass_yield_pct", rows))
        if avg_fpy is None:
            vals = [_num(r.get("first_pass_yield_pct")) for r in rows]
            vals = [v for v in vals if v is not None]
            avg_fpy = sum(vals) / len(vals) if vals else 94.0
        target = min(100.0, avg_fpy * 1.02)
        gap = max(0.0, target - avg_fpy)
        return [
            {"name": "Actual FPY", "value": round(avg_fpy, 1)},
            {"name": "Gap to target", "value": round(gap, 1)},
            {"name": "Headroom", "value": round(max(0.0, 100 - target), 1)},
        ]
    if re.search(r"status|open|in progress|completed|distribution|contribution|conversion|segment|source|product", title):
        grouped = _slices_from_category(rows, str(block.get("title") or ""))
        if grouped:
            return grouped
        groups: Dict[str, int] = defaultdict(int)
        for r in rows:
            st = str(r.get("status") or "").strip()
            if st:
                groups[st] += 1
        if len(groups) >= 2:
            return [
                {"name": name[:32], "value": float(cnt)}
                for name, cnt in sorted(groups.items(), key=lambda x: -x[1])[:8]
            ]
    return _slices_from_category(rows, str(block.get("title") or ""))


def _rows_match_schema(row: Dict[str, Any], columns: List[Dict[str, Any]]) -> bool:
    if not row:
        return False
    fields = {str(c.get("field") or "") for c in columns if isinstance(c, dict)}
    overlap = fields.intersection(row.keys())
    return len(overlap) >= max(2, len(fields) // 3)


def _aggregate_by_dimension(
    rows: List[Dict[str, Any]],
    dim: str,
    series_fields: List[str],
    series_source_map: Dict[str, str],
) -> List[Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = str(r.get(dim) or "Other")
        groups[key].append(r)
    out: List[Dict[str, Any]] = []
    ranked = sorted(groups.items(), key=lambda x: -len(x[1]))
    cap = len(ranked) if len(ranked) <= 24 else 24
    for dim_val, grp in ranked[:cap]:
        row: Dict[str, Any] = {dim: dim_val}
        main_val = 0.0
        for sf in series_fields:
            src = series_source_map.get(sf, sf)
            val = _series_numeric_value(grp, src)
            row[sf] = val
            if "target" not in sf.lower() and "benchmark" not in sf.lower():
                main_val = val or main_val
        for sf in series_fields:
            src = series_source_map.get(sf, sf)
            if src == _BENCHMARK_METRIC or "benchmark" in sf.lower():
                if (row.get(sf) or 0) == 0 and main_val:
                    row[sf] = round(main_val * 1.08, 2)
            elif (
                src == _TARGET_SYNTHETIC
                or "target" in sf.lower()
            ) and (row.get(sf) or 0) == 0 and main_val:
                row[sf] = round(main_val * 1.02, 2)
        out.append(row)
    return out


def _ensure_minimum_dashboard_charts(out: Dict[str, Any], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Legacy inventory filler — never invent charts for upload / prompt-driven apps."""
    from app_builder.services.page_layout_intent import resolve_dashboard_page_id
    from app_builder.services.sap_similar_tickets import is_sap_similarity_app

    if is_sap_similarity_app(out):
        return out

    meta = out.get("meta") if isinstance(out.get("meta"), dict) else {}
    # Upload / prompt apps already declare KPIs + tables (and put trends on Analytics).
    if (
        str(meta.get("dataModel") or "") == "upload_profile_v1"
        or str(meta.get("dataSource") or "").lower() in {"upload", "prompt"}
        or str(meta.get("dataTruth") or "").lower() in {"upload", "prompt"}
    ):
        return out

    if not rows:
        return out
    pages = list(out.get("pages") or [])
    nav = out.get("navigation") or []
    dash_id = resolve_dashboard_page_id(
        [(str(p.get("id") or ""), str(p.get("title") or "")) for p in pages if isinstance(p, dict)],
        [str(n.get("pageId") or "") for n in nav if isinstance(n, dict)],
    )
    if not dash_id:
        return out
    sample = rows[0]
    # Only for inventory-shaped rows — never dump warehouse charts onto vendor/sales apps.
    if "warehouse" not in sample and "quantity_on_hand" not in sample and "on_hand" not in sample:
        return out
    new_pages = []
    for page in pages:
        if not isinstance(page, dict) or str(page.get("id") or "") != dash_id:
            new_pages.append(page)
            continue
        blocks = list(page.get("blocks") or [])
        has_chart = any(
            isinstance(b, dict) and b.get("type") in ("lineChart", "barChart", "pieChart") for b in blocks
        )
        if has_chart:
            new_pages.append(page)
            continue
        bag = dict(out.get("data") or {})
        if "warehouse" in sample:
            bar_key = "chart_dashboard_stock_by_warehouse"
            blocks.append(
                {
                    "type": "barChart",
                    "title": "Stock by warehouse",
                    "dataKey": bar_key,
                    "xAxisKey": "warehouse",
                    "series": [{"dataKey": "quantity_on_hand", "name": "Units on hand"}],
                }
            )
            bag[bar_key] = _aggregate_by_dimension(
                rows,
                "warehouse",
                ["quantity_on_hand"],
                {"quantity_on_hand": "quantity_on_hand"},
            )
        line_key = "chart_dashboard_units_trend"
        blocks.append(
            {
                "type": "lineChart",
                "title": "Units on hand trend",
                "dataKey": line_key,
                "xAxisKey": "period",
                "series": [{"dataKey": "quantity_on_hand", "name": "Units on hand"}],
            }
        )
        bag[line_key] = _aggregate_line_rows(
            rows,
            "period",
            ["quantity_on_hand"],
            max_points=12,
            series_source_map={"quantity_on_hand": "quantity_on_hand"},
        )
        out["data"] = bag
        new_pages.append({**page, "blocks": blocks})
    out["pages"] = new_pages
    return out


def _seed_source_rows_in_bag(defn: Dict[str, Any], *, project_id: str = "") -> Dict[str, Any]:
    """Ensure every declared source dataset has rows before KPI/chart compute."""
    from app_builder.services.source_data_constants import DEFAULT_SOURCE_SEED_ROWS
    from app_builder.services.source_data_seeder import ensure_definition_seed_salt, seed_rows_for_dataset

    out = dict(defn)
    seed_salt = ensure_definition_seed_salt(out, project_id=project_id)
    bag = dict(out.get("data") or out.get("mock") or {})
    meta = dict(out.get("meta") or {})
    user_uploaded = (
        str(meta.get("dataSource") or "").lower() in {"upload", "prompt"}
        or str(meta.get("dataTruth") or "").lower() in {"upload", "prompt"}
        or str(meta.get("dataModel") or "") == "upload_profile_v1"
    )
    changed = False
    for ds in get_source_datasets(out):
        if not isinstance(ds, dict):
            continue
        dk = str(ds.get("dataKey") or "")
        cols = ds.get("columns") or []
        if not dk or not cols:
            continue
        existing = bag.get(dk) if isinstance(bag.get(dk), list) else None
        if existing and cols and not _rows_match_schema(existing[0], cols):
            bag.pop(dk, None)
            existing = None
            changed = True
        if user_uploaded and isinstance(existing, list) and existing:
            continue
        if not isinstance(bag.get(dk), list) or not bag.get(dk):
            bag[dk] = seed_rows_for_dataset(
                ds,
                row_count=DEFAULT_SOURCE_SEED_ROWS,
                human_headers=False,
                seed_salt=seed_salt,
            )
            changed = True
    if changed:
        out["data"] = bag
        out.pop("mock", None)
    return out


def _normalize_operational_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Force operational dates into 2025–2026 and stop IDs that look like the year 2000."""
    out: List[Dict[str, Any]] = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            out.append(row)
            continue
        nxt = dict(row)
        month_index = i % 24
        year = 2025 + month_index // 12
        month = (month_index % 12) + 1
        day = (i % 27) + 1
        stamp = f"{year}-{month:02d}-{day:02d} 08:00"
        for key, val in list(nxt.items()):
            if isinstance(val, str) and re.fullmatch(r"(INS|TKT|WO)-\d{4}$", val):
                nxt[key] = f"{val.split('-')[0]}-{year}-{i + 1:04d}"
            if re.search(r"date|_at$|occurred|inspected|ordered", str(key), re.I):
                text = str(val)
                parsed = re.match(r"(20\d{2})-(\d{2})", text)
                if not parsed or not (2025 <= int(parsed.group(1)) <= 2026):
                    nxt[key] = stamp
        out.append(nxt)
    return out


def recompute_derived_data(defn: Dict[str, Any]) -> Dict[str, Any]:
    """Recompute every screen from source rows, then restore the changes made through chat."""
    from app_builder.services.json_app_edits import replay_edits

    return replay_edits(_recompute_derived_data_core(defn))


def _recompute_derived_data_core(defn: Dict[str, Any]) -> Dict[str, Any]:
    """Fill KPI bundles, analytics tables, and chart series from source_* rows."""
    from app_builder.services.sap_similar_tickets import (
        is_sap_similarity_app,
        recompute_sap_dashboard_from_tickets,
    )

    if is_sap_similarity_app(defn):
        from app_builder.services.sap_similar_tickets import seed_sap_tickets_if_empty

        seeded = seed_sap_tickets_if_empty(defn)
        return recompute_sap_dashboard_from_tickets(seeded)

    out = _seed_source_rows_in_bag(defn)
    bag = dict(out.get("data") or out.get("mock") or {})
    meta_prof = out.get("meta") if isinstance(out.get("meta"), dict) else {}
    profile = meta_prof.get("dataProfile") if isinstance(meta_prof.get("dataProfile"), dict) else {}
    _, rows_early = _primary_source_rows(out)
    if rows_early and profile:
        from app_builder.services.ticket_analytics import apply_support_derived_data, is_support_ticket_profile

        if is_support_ticket_profile(profile):
            out = apply_support_derived_data(out, rows_early, profile)
            bag = dict(out.get("data") or {})
            meta_prof = dict(out.get("meta") or {})
            truth = str(meta_prof.get("dataTruth") or meta_prof.get("dataSource") or "").lower()
            if truth in ("upload", "prompt"):
                meta_prof["dataSource"] = truth
            else:
                meta_prof["dataSource"] = "computed_from_source"
            out["meta"] = meta_prof
            out["data"] = bag
            out.pop("mock", None)
            return out
    uploaded = (
        str((out.get("meta") or {}).get("dataSource") or "") == "upload"
        or str((out.get("meta") or {}).get("dataTruth") or "") == "upload"
        or str((out.get("meta") or {}).get("dataModel") or "") == "upload_profile_v1"
    )
    if not uploaded:
        for key, val in list(bag.items()):
            if isinstance(val, list) and val and isinstance(val[0], dict):
                bag[key] = _normalize_operational_rows(val)
    out["data"] = bag
    _, rows = _primary_source_rows(out)

    for page in out.get("pages") or []:
        if not isinstance(page, dict):
            continue
        for block in page.get("blocks") or []:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            dk = str(block.get("dataKey") or "")
            if not dk or dk.startswith(SOURCE_PREFIX):
                continue

            if btype == "kpiRow":
                from app_builder.services.kpi_registry import (
                    dedupe_kpi_items_by_value_key,
                    prompt_kpi_cap,
                )

                bundle: Dict[str, str] = {}
                items = list(block.get("items") or [])
                items = [
                    it
                    for it in items
                    if isinstance(it, dict)
                    and not _KPI_LABEL_SKIP.search(
                        f"{it.get('label') or ''} {it.get('valueKey') or ''}"
                    )
                ]
                req = str((out.get("meta") or {}).get("requirement") or "")
                items = dedupe_kpi_items_by_value_key(
                    items,
                    cap=prompt_kpi_cap(req) or _MAX_KPI_ITEMS,
                )
                colors = ("primary", "success", "warning", "error", "info", "default")
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    label = str(item.get("label") or "")
                    vk = str(item.get("valueKey") or _slug(label))
                    bundle[vk] = _compute_kpi_value(label, vk, rows)
                    item.setdefault("valueKey", vk)
                if not items and bundle:
                    pass
                if not items:
                    for i, vk in enumerate(list(bundle.keys()) if bundle else []):
                        items.append(
                            {
                                "label": vk.replace("_", " ").title(),
                                "valueKey": vk,
                                "color": colors[i % len(colors)],
                            }
                        )
                if not bundle and items:
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        label = str(item.get("label") or "")
                        vk = str(item.get("valueKey") or _slug(label))
                        bundle[vk] = _compute_kpi_value(label, vk, rows)
                # No invented KPI fallbacks — empty kpiRow stays empty if prompt/LLM gave none.
                block["items"] = items
                bag[dk] = bundle
                continue

            if btype == "dataTable" and dk.startswith("rag_"):
                continue

            if btype == "dataTable":
                cols = block.get("columns") or []
                fields = [str(c.get("field")) for c in cols if isinstance(c, dict) and c.get("field")]
                table_rows = []
                table_source = rows if str((out.get("meta") or {}).get("dataModel") or "") == "upload_profile_v1" else rows[:24]
                for r in table_source:
                    if fields:
                        table_rows.append({f: _table_field_value(r, f) for f in fields})
                    else:
                        table_rows.append(dict(r))
                bag[dk] = table_rows
                continue

            if btype in ("lineChart", "barChart"):
                sample = rows[0] if rows else {}
                series_keys = _dedupe_series_keys(block, sample)
                if not series_keys:
                    series_keys = ["value"]
                smap = _series_source_map(block, sample)
                title_for_series = str(block.get("title") or "").lower()
                if "low stock" in title_for_series or "below reorder" in title_for_series:
                    series_keys = ["low_stock_count"]
                    smap = {"low_stock_count": "low_stock_count"}
                    block["series"] = [{"dataKey": "low_stock_count", "name": "Low Stock Items"}]
                elif "high risk" in title_for_series:
                    series_keys = ["high_risk_count"]
                    smap = {"high_risk_count": "high_risk_count"}
                    block["series"] = [{"dataKey": "high_risk_count", "name": "High Risk Materials"}]
                elif "inventory value" in title_for_series and "inventory_value_inr" not in sample and "inventory_value" not in sample:
                    series_keys = ["inventory_value"]
                    smap = {"inventory_value": "inventory_value"}
                    block["series"] = [{"dataKey": "inventory_value", "name": "Inventory Value"}]
                if re.search(r"\bcount\b", str(block.get("title") or ""), re.I):
                    smap = {key: _COUNT_METRIC for key in series_keys}
                x_field = _chart_x_field(block, sample)
                title_l = str(block.get("title") or "").lower()
                # Analytics trend lineCharts keep a time axis when the block asked for period/date/month.
                declared_x = str(block.get("xAxisKey") or "")
                wants_time_axis = (
                    btype == "lineChart"
                    and declared_x in ("period", "date", "month", "week")
                ) or ("trend" in title_l and btype == "lineChart")
                if not wants_time_axis:
                    if "risk" in title_l and "risk_level" in sample:
                        x_field = "risk_level"
                    elif "category" in title_l and "category" in sample:
                        x_field = "category"
                if wants_time_axis:
                    if declared_x in sample:
                        x_field = declared_x
                    elif "month" in sample:
                        x_field = "month"
                    elif "period" in sample or "date" in sample:
                        x_field = "period" if "period" in sample else "date"
                    else:
                        x_field = "period"
                if x_field in sample and x_field not in ("period", "date"):
                    bag[dk] = _aggregate_by_dimension(rows, x_field, series_keys, smap)
                    if re.search(r"inventory value|stock value", title_l) and (
                        "quantity_on_hand" in sample or "on_hand" in sample
                    ):
                        valued = []
                        grouped: Dict[str, float] = defaultdict(float)
                        for src_row in rows:
                            grouped[str(src_row.get(x_field) or "Other")] += (
                                (_num(src_row.get("quantity_on_hand")) or _num(src_row.get("on_hand")) or 0)
                                * (_num(src_row.get("unit_cost")) or _num(src_row.get("unit_price")) or 0)
                            )
                        for point in bag[dk]:
                            label = str(point.get(x_field) or "")
                            valued.append({**point, **{key: round(grouped.get(label, 0.0), 2) for key in series_keys}})
                        bag[dk] = valued
                    block["xAxisKey"] = x_field
                else:
                    bag[dk] = _aggregate_line_rows(
                        rows,
                        "period",
                        series_keys,
                        max_points=24,
                        series_source_map=smap,
                    )
                    block["xAxisKey"] = str(block.get("xAxisKey") or "period")
                    if block["xAxisKey"] in ("name", "label"):
                        block["xAxisKey"] = "period"
                continue

            if btype == "pieChart":
                pie = _pie_from_rows(block, rows)
                if len(pie) >= 2:
                    bag[dk] = pie
                continue

    out["data"] = bag
    out.pop("mock", None)
    out = _ensure_minimum_dashboard_charts(out, rows)
    meta = dict(out.get("meta") or {})
    truth = str(meta.get("dataTruth") or meta.get("dataSource") or "").lower()
    if truth in ("upload", "prompt"):
        meta["dataSource"] = truth
    else:
        meta["dataSource"] = "computed_from_source"
    out["meta"] = meta
    out = _hide_empty_chart_blocks(out, bag)
    return out


def _chart_data_is_empty(bag: Dict[str, Any], data_key: str, block: Dict[str, Any]) -> bool:
    payload = bag.get(data_key)
    btype = str(block.get("type") or "")
    if btype == "pieChart":
        if not isinstance(payload, list) or len(payload) < 2:
            return True
        return not any(_num(row.get("value")) for row in payload if isinstance(row, dict))
    if btype in ("lineChart", "barChart"):
        if not isinstance(payload, list) or not payload:
            return True
        series = block.get("series") or []
        keys = [str(s.get("dataKey") or "") for s in series if isinstance(s, dict) and s.get("dataKey")]
        if not keys:
            keys = ["value"]
        total = 0.0
        for row in payload:
            if not isinstance(row, dict):
                continue
            for k in keys:
                total += abs(_num(row.get(k)) or 0)
        return total == 0
    return False


def _hide_empty_chart_blocks(defn: Dict[str, Any], bag: Dict[str, Any]) -> Dict[str, Any]:
    """Do not render chart widgets with no plottable series."""
    out = dict(defn)
    for page in out.get("pages") or []:
        if not isinstance(page, dict):
            continue
        blocks = []
        for block in page.get("blocks") or []:
            if not isinstance(block, dict):
                blocks.append(block)
                continue
            if block.get("type") in ("lineChart", "barChart", "pieChart"):
                dk = str(block.get("dataKey") or "")
                if dk and _chart_data_is_empty(bag, dk, block):
                    continue
            blocks.append(block)
        page["blocks"] = blocks
    out["pages"] = out.get("pages") or []
    return out


def _rows_have_dates(rows: List[Dict[str, Any]]) -> bool:
    for row in rows[:12]:
        if not isinstance(row, dict):
            continue
        for key, val in row.items():
            if re.search(r"date|_at$|occurred|inspected|ordered", str(key), re.I):
                return True
            if isinstance(val, str) and re.match(r"20\d{2}-\d{2}", val):
                return True
    return False


def _shared_table_rows(defn: Dict[str, Any]) -> List[Dict[str, Any]]:
    bag = defn.get("data") if isinstance(defn.get("data"), dict) else {}
    best: List[Dict[str, Any]] = []
    for page in defn.get("pages") or []:
        if not isinstance(page, dict):
            continue
        for block in page.get("blocks") or []:
            if not isinstance(block, dict) or block.get("type") != "dataTable":
                continue
            rows = bag.get(block.get("dataKey"))
            if isinstance(rows, list) and len(rows) > len(best) and rows and isinstance(rows[0], dict):
                best = rows
    return best


def _refresh_display_from_shared_rows(defn: Dict[str, Any]) -> Dict[str, Any]:
    """KPIs, charts, tables, and the download all read one row set from 2025–2026."""
    out = dict(defn)
    bag = dict(out.get("data") or {})
    uploaded = (
        str((out.get("meta") or {}).get("dataSource") or "") == "upload"
        or str((out.get("meta") or {}).get("dataTruth") or "") == "upload"
        or str((out.get("meta") or {}).get("dataModel") or "") == "upload_profile_v1"
    )
    if not uploaded:
        for key, val in list(bag.items()):
            if isinstance(val, list) and val and isinstance(val[0], dict):
                bag[key] = _normalize_operational_rows(val)
    out["data"] = bag
    rows = _shared_table_rows(out)
    if not rows:
        return out
    for page in out.get("pages") or []:
        if not isinstance(page, dict):
            continue
        for block in page.get("blocks") or []:
            if not isinstance(block, dict):
                continue
            btype = str(block.get("type") or "")
            dk = str(block.get("dataKey") or "")
            title = str(block.get("title") or "").lower()
            x_key = str(block.get("xAxisKey") or "")
            time_chart = x_key in ("period", "date", "") or "over time" in title or "trend" in title
            if btype in ("lineChart", "barChart") and dk and time_chart and _rows_have_dates(rows):
                sample = rows[0]
                series_keys = _dedupe_series_keys(block, sample) or ["value"]
                smap = _series_source_map(block, sample)
                plotted = _aggregate_line_rows(
                    rows,
                    "period",
                    series_keys,
                    max_points=24,
                    series_source_map=smap,
                )
                if plotted and all(
                    not (row.get(sk) or 0)
                    for row in plotted
                    for sk in series_keys
                    if "target" not in sk.lower()
                ):
                    measure = _best_measure(sample, str(block.get("title") or ""))
                    if measure:
                        series_keys = [measure]
                        plotted = _aggregate_line_rows(
                            rows,
                            "period",
                            series_keys,
                            max_points=24,
                            series_source_map={measure: measure},
                        )
                block["series"] = [
                    next(
                        (
                            s for s in (block.get("series") or [])
                            if isinstance(s, dict) and str(s.get("dataKey") or "") == sk
                        ),
                        {"dataKey": sk, "name": sk.replace("_", " ").title()},
                    )
                    for sk in series_keys
                ]
                bag[dk] = plotted
                block["xAxisKey"] = "period"
            elif btype == "pieChart" and dk:
                pie = _pie_from_rows(block, rows)
                if len(pie) >= 2:
                    bag[dk] = pie
    out["data"] = bag
    return out


def _llm_authored_definition(defn: Dict[str, Any]) -> bool:
    meta = defn.get("meta") if isinstance(defn.get("meta"), dict) else {}
    gb = str(meta.get("generatedBy") or "").lower()
    return "llm" in gb


def apply_source_data_pipeline(
    defn: Dict[str, Any],
    *,
    requirement: str = "",
    prd: str = "",
    seed_if_empty: bool = False,
    project_id: str = "",
    recompute_from_source: Optional[bool] = None,
) -> Dict[str, Any]:
    """Recompute data from source rows, then (re)attach one AI agent screen per named agent or Dashboard KPI."""
    from app_builder.services.json_app_edits import replay_edits
    from app_builder.services.kpi_agents import apply_kpi_agents, strip_kpi_agents

    out = _apply_source_data_pipeline_core(
        strip_kpi_agents(defn),
        requirement=requirement,
        prd=prd,
        seed_if_empty=seed_if_empty,
        project_id=project_id,
        recompute_from_source=recompute_from_source,
    )
    return replay_edits(apply_kpi_agents(out, requirement=requirement, prd=prd))


def _apply_source_data_pipeline_core(
    defn: Dict[str, Any],
    *,
    requirement: str = "",
    prd: str = "",
    seed_if_empty: bool = False,
    project_id: str = "",
    recompute_from_source: Optional[bool] = None,
) -> Dict[str, Any]:
    from app_builder.services.source_data_constants import (
        DEFAULT_SOURCE_SEED_ROWS,
        MAX_AUTO_SOURCE_ROWS,
    )
    from app_builder.services.source_data_seeder import ensure_definition_seed_salt, seed_rows_for_dataset
    from app_builder.services.source_dataset_planner import ensure_source_datasets_on_definition
    from app_builder.services.sap_similar_tickets import (
        detach_sap_similarity_for_prompt,
        should_seed_sap_tickets,
    )

    out = detach_sap_similarity_for_prompt(dict(defn), prd=prd, requirement=requirement)
    meta0 = out.get("meta") if isinstance(out.get("meta"), dict) else {}
    ds0 = str(meta0.get("dataSource") or "").lower()
    if ds0 not in {"upload", "prompt"}:
        from app_builder.services.prompt_source_upload import apply_prompt_embedded_table

        out, requirement = apply_prompt_embedded_table(out, requirement or "")
    llm_authored = _llm_authored_definition(out)
    meta_after = out.get("meta") if isinstance(out.get("meta"), dict) else {}
    prompt_data = (
        str(meta_after.get("dataSource") or "").lower() in {"upload", "prompt"}
        or str(meta_after.get("dataTruth") or "").lower() in {"upload", "prompt"}
        or str(meta_after.get("dataModel") or "") == "upload_profile_v1"
    )
    if llm_authored and not prompt_data:
        from app_builder.services.generated_data_validation import validate_generated_definition
        from app_builder.services.predict_config import attach_predict_config

        from app_builder.services.source_dataset_planner import align_llm_tables_to_canonical_source

        out = align_llm_tables_to_canonical_source(
            out, requirement=requirement, prd="", seed_if_missing=True,
        )
        meta = dict(out.get("meta") or {})
        meta.update(dataSource="llm_generated", dataModel="llm_generated_v1")
        if requirement:
            meta["requirement"] = requirement
        if not meta.get("sourceDatasets"):
            meta["sourceDatasets"] = [
                {"id": str(block["dataKey"]), "dataKey": block["dataKey"],
                 "title": block.get("title") or page.get("title") or block["dataKey"],
                 "columns": block["columns"]}
                for page in out.get("pages") or []
                for block in page.get("blocks") or []
                if isinstance(block, dict) and block.get("type") == "dataTable"
            ]
        out["meta"] = meta
        out["data"] = dict(out.get("data") or out.get("mock") or {})
        out.pop("mock", None)
        out = _refresh_display_from_shared_rows(out)
        out = uniquify_block_data_keys(out)
        pgs = [p for p in (out.get("pages") or []) if isinstance(p, dict)]
        if len({p.get("id") for p in pgs}) != len(pgs):
            keep: Dict[Any, Dict[str, Any]] = {}
            for p in pgs:  # repeated page id from an LLM shell: keep the richest copy
                cur = keep.get(p.get("id"))
                if cur is None or len(p.get("blocks") or []) > len(cur.get("blocks") or []):
                    keep[p.get("id")] = p
            seen_ids: set = set()
            out["pages"] = [keep[p.get("id")] for p in pgs if not (p.get("id") in seen_ids or seen_ids.add(p.get("id")))]
            seen_nav_ids: set = set()
            out["navigation"] = [
                n for n in (out.get("navigation") or [])
                if not (isinstance(n, dict) and (n.get("pageId") in seen_nav_ids or seen_nav_ids.add(n.get("pageId"))))
            ]
        validate_generated_definition(out)
        from app_builder.services.navigation_labels import normalize_definition_navigation

        return attach_predict_config(normalize_definition_navigation(out))
    if llm_authored:
        seed_if_empty = False
    # A file attached to the prompt already declares the columns. Inferring a
    # domain schema here would drop those rows before charts and download run.
    keep_upload = (
        str((out.get("meta") or {}).get("dataSource") or "").lower() in {"upload", "prompt"}
        or str((out.get("meta") or {}).get("dataTruth") or "").lower() in {"upload", "prompt"}
        or str((out.get("meta") or {}).get("dataModel") or "") == "upload_profile_v1"
    ) and any(
        isinstance(ds, dict) and str(ds.get("dataKey") or "") == "source_uploaded_template"
        for ds in ((out.get("meta") or {}).get("sourceDatasets") or [])
    )
    if not keep_upload:
        out = ensure_source_datasets_on_definition(out, requirement=requirement, prd="")
    seed_salt = ensure_definition_seed_salt(out, project_id=project_id)
    bag = dict(out.get("data") or out.get("mock") or {})
    meta = dict(out.get("meta") or {})
    user_uploaded = (
        str(meta.get("dataSource") or "").lower() in {"upload", "prompt"}
        or str(meta.get("dataTruth") or "").lower() in {"upload", "prompt"}
        or str(meta.get("dataModel") or "") == "upload_profile_v1"
    )
    if recompute_from_source is None:
        recompute_from_source = user_uploaded or should_seed_sap_tickets(out, prd=prd, requirement=requirement)
    if llm_authored and not user_uploaded:
        recompute_from_source = should_seed_sap_tickets(out, prd=prd, requirement=requirement)
    active_keys = {str(ds.get("dataKey") or "") for ds in get_source_datasets(out)}
    for key in list(bag.keys()):
        if str(key).startswith(SOURCE_PREFIX) and key not in active_keys:
            bag.pop(key, None)
    for ds in get_source_datasets(out):
        dk = str(ds.get("dataKey") or "")
        cols = ds.get("columns") or []
        if not dk:
            continue
        existing = bag.get(dk) if isinstance(bag.get(dk), list) else None
        if existing and cols and not _rows_match_schema(existing[0], cols):
            existing = None
            bag.pop(dk, None)
        if (
            not user_uploaded
            and isinstance(bag.get(dk), list)
            and len(bag[dk]) > MAX_AUTO_SOURCE_ROWS
        ):
            bag[dk] = bag[dk][:MAX_AUTO_SOURCE_ROWS]
        if seed_if_empty and (not isinstance(bag.get(dk), list) or not bag.get(dk)):
            bag[dk] = seed_rows_for_dataset(
                ds,
                row_count=DEFAULT_SOURCE_SEED_ROWS,
                human_headers=False,
                seed_salt=seed_salt,
            )
    out["data"] = bag
    out.pop("mock", None)
    out = _repair_definition_pages(out, prd=prd, requirement=requirement)
    if requirement:
        meta = dict(out.get("meta") or {})
        meta["requirement"] = requirement
        out["meta"] = meta
    from app_builder.services.predict_config import attach_predict_config

    out = attach_predict_config(out)
    from app_builder.services.sap_similar_tickets import (
        seed_sap_tickets_if_empty,
        should_seed_sap_tickets,
    )

    if not should_seed_sap_tickets(out, prd=prd, requirement=requirement):
        for stale in (
            "source_sap_tickets",
            "sap_ticket_rag",
            "table_sap_tickets",
        ):
            bag.pop(stale, None)
        out["data"] = bag
    out = seed_sap_tickets_if_empty(out, prd=prd, requirement=requirement)
    from app_builder.services.sap_community_rag import enrich_definition_tickets

    meta = out.get("meta") if isinstance(out.get("meta"), dict) else {}
    caps = meta.get("capabilities") or []
    if meta.get("domain") == "sap" or (isinstance(caps, list) and "sap_similar_tickets" in caps):
        out = enrich_definition_tickets(out, force=False)
    meta = dict(out.get("meta") or {})
    if llm_authored and str(meta.get("dataSource") or "").lower() not in ("upload", "prompt"):
        meta["dataSource"] = "llm_generated"
        out["meta"] = meta
    if recompute_from_source:
        out = recompute_derived_data(out)
    out = uniquify_block_data_keys(out)
    from app_builder.services.navigation_labels import normalize_definition_navigation

    return normalize_definition_navigation(out)


def uniquify_block_data_keys(defn: Dict[str, Any]) -> Dict[str, Any]:
    """Each block needs its own dataset key; copy shared source rows onto aliases."""
    out = dict(defn)
    bag = dict(out.get("data") or out.get("mock") or {})
    seen: set = set()
    pages = []
    for page in out.get("pages") or []:
        if not isinstance(page, dict):
            pages.append(page)
            continue
        pid = str(page.get("id") or "page")
        blocks = []
        for index, block in enumerate(page.get("blocks") or []):
            if not isinstance(block, dict) or not block.get("dataKey"):
                blocks.append(block)
                continue
            key = str(block.get("dataKey") or "")
            if key not in seen:
                seen.add(key)
                blocks.append(block)
                continue
            alias = f"{key}_{pid}"
            n = 2
            while alias in seen or alias in bag and alias != key:
                alias = f"{key}_{pid}_{n}"
                n += 1
            seen.add(alias)
            if key in bag:
                value = bag[key]
                bag[alias] = dict(value) if isinstance(value, dict) else list(value) if isinstance(value, list) else value
            blocks.append({**block, "dataKey": alias})
        pages.append({**page, "blocks": blocks})
    out["pages"] = pages
    out["data"] = bag
    # AppDefinition schema only persists `mock`; keep both in sync for round-trips.
    out["mock"] = dict(bag)
    return out


def definition_with_synced_mock(defn: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure pipeline `data` is mirrored onto `mock` for AppDefinition.model_validate."""
    out = dict(defn)
    bag = dict(out.get("data") or out.get("mock") or {})
    out["data"] = bag
    out["mock"] = dict(bag)
    return out


def _repair_definition_pages(defn: Dict[str, Any], *, prd: str = "", requirement: str = "") -> Dict[str, Any]:
    """Rebuild empty page blocks from PRD (hosted apps often ship with dashboard-only blocks)."""
    meta = defn.get("meta") if isinstance(defn.get("meta"), dict) else {}
    if str(meta.get("dataModel") or "") == "upload_profile_v1":
        return defn
    if str(meta.get("dataTruth") or meta.get("dataSource") or "").lower() in ("upload", "prompt"):
        profile = meta.get("dataProfile") if isinstance(meta.get("dataProfile"), dict) else {}
        if profile:
            return defn
    if _llm_authored_definition(defn):
        return defn
    try:
        from app_builder.schemas.app_definition import AppDefinition
        from app_builder.services.page_layout_intent import (
            enforce_page_role_blocks,
            repair_pages_with_no_blocks,
        )

        model = AppDefinition.model_validate(defn)
        model = repair_pages_with_no_blocks(model, prd=prd, requirement=requirement)
        model = enforce_page_role_blocks(model, prd=prd)
        from app_builder.services.dashboard_layout import apply_dashboard_analytics_product_rules

        model = apply_dashboard_analytics_product_rules(model, prd=prd, requirement=requirement)
        from app_builder.services.intelligence_pages import ensure_intelligence_features
        from app_builder.services.llm_observability_pages import ensure_observability_features

        model = ensure_intelligence_features(model, prd=prd, requirement=requirement)
        model = ensure_observability_features(model, prd=prd, requirement=requirement)
        from app_builder.services.sap_similar_tickets import ensure_sap_similar_ticket_features

        model = ensure_sap_similar_ticket_features(model, prd=prd, requirement=requirement)
        dumped = model.model_dump(mode="json")
        from app_builder.services.app_definition_validator import validate_all_screens

        return validate_all_screens(dumped, prd=prd, requirement=requirement)
    except Exception as exc:
        import logging

        logging.getLogger(__name__).warning("[pipeline] page repair skipped: %s", exc)
        return defn
