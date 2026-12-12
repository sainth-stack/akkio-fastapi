"""Per-app predict form: numeric source columns + user-chosen target field."""
from __future__ import annotations

import re
from typing import Any, Dict, List

from app_builder.services.source_dataset_planner import get_source_datasets

_NON_PREDICT_FIELD = re.compile(
    r"^(status|shift|product|production_line|root_cause|severity|event_type|"
    r"customer|category|machine|equipment|inspection_id|work_order_id|order_id|"
    r"customer_id|product_name|.*_id)$",
    re.I,
)

# Observability / LLM-usage fields must never appear in the Predict form —
# they are logging counters, not operational inputs to forecast.
_OBSERVABILITY_KPI_FIELD = re.compile(
    r"(total[_\s]outputs?|tokens?[_\s]used|model[_\s]cost|cost[_\s]usd"
    r"|input[_\s]tokens?|output[_\s]tokens?|total[_\s]tokens?|llm[_\s]calls?"
    r"|prompt[_\s]count|est[._\s]cost)",
    re.I,
)


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (s or "").lower()).strip("_")


def _avg_from_rows(rows: List[Dict[str, Any]], field: str) -> float:
    from app_builder.services.operational_metrics_compute import _num

    nums = [_num(r.get(field)) for r in rows]
    vals = [n for n in nums if n is not None]
    return sum(vals) / len(vals) if vals else 0.0


def _source_rows(defn: Dict[str, Any]) -> List[Dict[str, Any]]:
    bag = defn.get("data") or defn.get("mock") or {}
    for ds in get_source_datasets(defn):
        dk = str(ds.get("dataKey") or "")
        src_rows = bag.get(dk) if isinstance(bag.get(dk), list) else []
        if src_rows:
            return src_rows
    for key, val in bag.items():
        if str(key).startswith("source_") and isinstance(val, list) and val:
            return val
    return []


def _default_baseline(key: str, label: str = "") -> float:
    blob = f"{key} {label}".lower()
    if "stock-out" in blob or "stockout" in blob or "stock_out" in blob:
        return 6.0
    if "safety" in blob:
        return 80.0
    if "reorder" in blob:
        return 120.0
    if "on_hand" in blob or "warehouse stock" in blob or "current stock" in blob or "quantity" in blob:
        return 420.0
    if "cost" in blob or "price" in blob or "value" in blob:
        return 48.0
    if "lead" in blob or "days" in blob:
        return 12.0
    if "rate" in blob or "pct" in blob or "yield" in blob:
        return 96.4
    if "defect" in blob:
        return 2.4
    return 25.0


def _kpi_number(defn: Dict[str, Any], key: str) -> float:
    bag = defn.get("data") or defn.get("mock") or {}
    if not isinstance(bag, dict):
        return 0.0
    raw = None
    for name, value in bag.items():
        if str(name).startswith("kpis_") and isinstance(value, dict) and key in value:
            raw = value.get(key)
            break
    if raw in (None, ""):
        return 0.0
    from app_builder.services.synthetic_predict import _float

    return float(_float(raw, 0.0) or 0.0)


def resolve_predict_baseline(defn: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, float]:
    """Use KPI values and source-column averages from the uploaded rows."""
    rows = _source_rows(defn)
    keys = [str(f.get("key") or "") for f in cfg.get("fields") or [] if isinstance(f, dict) and f.get("key")]
    stored = cfg.get("baseline") if isinstance(cfg.get("baseline"), dict) else {}
    out: Dict[str, float] = {}
    for key in keys:
        val = 0.0
        if rows:
            val = round(_avg_from_rows(rows, key), 4)
        if not val:
            val = _kpi_number(defn, key)
        if not val:
            raw = stored.get(key)
            val = float(raw) if raw not in (None, "") else 0.0
        if val == 0.0:
            label = next(
                (str(f.get("label") or "") for f in cfg.get("fields") or [] if str(f.get("key") or "") == key),
                key,
            )
            val = _default_baseline(key, label)
        out[key] = val
    return out


def _field_is_predictable(field: str, header: str, ctype: str, rows: List[Dict[str, Any]]) -> bool:
    from app_builder.services.operational_metrics_compute import _num

    if not field or _NON_PREDICT_FIELD.match(field):
        return False
    if ctype == "string":
        return False
    numeric_hits = 0
    if rows:
        numeric_hits = sum(1 for r in rows[:12] if _num(r.get(field)) is not None)
    if ctype == "datetime":
        return numeric_hits >= max(1, len(rows[:12]) // 3)
    if ctype == "number":
        return True
    strict_numeric_hits = sum(
        1 for row in rows[:12]
        if isinstance(row.get(field), (int, float)) and not isinstance(row.get(field), bool)
        or isinstance(row.get(field), str) and re.fullmatch(r"[+-]?\d+(?:\.\d+)?", row[field].strip())
    )
    if rows and strict_numeric_hits >= max(1, len(rows[:12]) // 3):
        return True
    if not re.search(
        r"hours|pct|rate|qty|count|units|total|price|output|defect|yield|downtime|mtbf|mttr|oee|scrap|passed|inspected",
        f"{field} {header}",
        re.I,
    ):
        return False
    if rows:
        if numeric_hits < max(1, len(rows[:12]) // 3):
            return False
    return True


_MAINTENANCE_FIELD = re.compile(r"mtbf|mttr|downtime|oee|work_order", re.I)


def _maintenance_context(defn: Dict[str, Any]) -> bool:
    meta = defn.get("meta") or {}
    blob = " ".join(
        str(meta.get(key) or "")
        for key in ("requirement", "prd", "description", "domain", "appName")
    )
    return bool(re.search(r"maintenance|\bmtbf\b|\bmttr\b|work order|downtime|\boee\b", blob, re.I))


def _append_field(
    fields: List[Dict[str, Any]],
    seen: set,
    key: str,
    label: str,
    unit: str = "",
    *,
    allow_maintenance: bool = False,
) -> None:
    if not key or key in seen:
        return
    if _MAINTENANCE_FIELD.search(f"{key} {label}") and not allow_maintenance:
        return
    if _OBSERVABILITY_KPI_FIELD.search(f"{key} {label}"):
        return  # never put LLM usage counters in the Predict form
    seen.add(key)
    fields.append({"key": key, "label": label or key.replace("_", " ").title(), "unit": unit})


def build_predict_config(defn: Dict[str, Any]) -> Dict[str, Any]:
    """Prediction inputs from this app's KPIs and table columns, not a fixed maintenance form."""
    rows: List[Dict[str, Any]] = _source_rows(defn)
    numeric_fields: List[Dict[str, Any]] = []
    seen: set = set()
    allow_maintenance = _maintenance_context(defn)

    for page in defn.get("pages") or []:
        if not isinstance(page, dict):
            continue
        for block in page.get("blocks") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "kpiRow":
                for item in block.get("items") or []:
                    if not isinstance(item, dict):
                        continue
                    key = str(item.get("valueKey") or "")
                    label = str(item.get("label") or key.replace("_", " ").title())
                    _append_field(numeric_fields, seen, key, label, _unit_for_field(key, label), allow_maintenance=allow_maintenance)
            if block.get("type") == "dataTable":
                for col in block.get("columns") or []:
                    if not isinstance(col, dict):
                        continue
                    field = str(col.get("field") or "")
                    header = str(col.get("header") or field.replace("_", " ").title())
                    if not _field_is_predictable(field, header, str(col.get("type") or ""), rows):
                        continue
                    _append_field(numeric_fields, seen, field, header, _unit_for_field(field, header), allow_maintenance=allow_maintenance)

    for ds in get_source_datasets(defn):
        for col in ds.get("columns") or []:
            if not isinstance(col, dict):
                continue
            field = str(col.get("field") or "")
            header = str(col.get("header") or field.replace("_", " ").title())
            if not _field_is_predictable(field, header, str(col.get("type") or ""), rows):
                continue
            _append_field(numeric_fields, seen, field, header, _unit_for_field(field, header), allow_maintenance=allow_maintenance)

    default_target = numeric_fields[0]["key"] if numeric_fields else ""
    baseline = {}
    for f in numeric_fields:
        key = str(f["key"])
        avg = round(_avg_from_rows(rows, key), 4) if rows else 0.0
        baseline[key] = avg or _kpi_number(defn, key) or _default_baseline(key, str(f.get("label") or ""))

    return {
        "version": 1,
        "targetField": default_target,
        "fields": numeric_fields,
        "baseline": baseline,
        "description": "Choose a metric from this app. Inputs use the same labels as the dashboard.",
    }


def attach_predict_config(defn: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(defn)
    meta = dict(out.get("meta") or {})
    meta["predictConfig"] = build_predict_config(out)
    out["meta"] = meta
    return out


def _unit_for_field(field: str, header: str = "") -> str:
    blob = f"{field} {header}".lower()
    if "pct" in blob or "rate" in blob or "yield" in blob or "oee" in blob:
        return "%"
    if "hours" in blob or "mtbf" in blob or "mttr" in blob or "downtime" in blob:
        return "h"
    if "inr" in blob or "lakh" in blob or "annual spend" in blob:
        return "₹ L"
    if "price" in blob or "spend" in blob or "revenue" in blob or "cost" in blob:
        return "$"
    return ""
