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


def resolve_predict_baseline(defn: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Baseline per column: numeric → average; categorical → most common value."""
    rows = _source_rows(defn)
    field_meta = {
        str(f.get("key") or ""): f
        for f in (cfg.get("fields") or [])
        if isinstance(f, dict) and f.get("key")
    }
    stored = cfg.get("baseline") if isinstance(cfg.get("baseline"), dict) else {}
    out: Dict[str, Any] = {}
    for key, meta in field_meta.items():
        input_type = str(meta.get("inputType") or "number")
        raw = stored.get(key)
        if input_type != "number":
            if raw not in (None, ""):
                out[key] = str(raw)
            elif rows:
                out[key] = _mode_value(rows, key)
            else:
                opts = meta.get("options") or []
                out[key] = str(opts[0]) if opts else ""
            continue
        val = 0.0
        if rows:
            val = round(_avg_from_rows(rows, key), 4)
        if not val:
            val = _kpi_number(defn, key)
        if not val and raw not in (None, ""):
            try:
                val = float(raw)
            except (TypeError, ValueError):
                val = 0.0
        if val == 0.0:
            val = _default_baseline(key, str(meta.get("label") or key))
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
        r"hours|pct|rate|qty|count|units|total|price|spend|lakh|amount|order|purchase|"
        r"rating|score|output|defect|yield|downtime|mtbf|mttr|oee|scrap|passed|inspected",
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


def _is_upload_app(defn: Dict[str, Any]) -> bool:
    meta = defn.get("meta") if isinstance(defn.get("meta"), dict) else {}
    return (
        str(meta.get("dataModel") or "") == "upload_profile_v1"
        or str(meta.get("dataSource") or "").lower() in {"upload", "prompt"}
        or str(meta.get("dataTruth") or "").lower() in {"upload", "prompt"}
    )


_AGGREGATE_PREDICT_KEY = re.compile(
    r"^(avg_|average_|total_primary_|total_records|high_risk_count|category_group)",
    re.I,
)


def _column_is_numeric(field: str, header: str, ctype: str, rows: List[Dict[str, Any]]) -> bool:
    # IDs / labels stay categorical even if the profiler marked them number.
    if _NON_PREDICT_FIELD.match(field or ""):
        return False
    if ctype == "string":
        return False
    if _field_is_predictable(field, header, ctype or "number", rows):
        return True
    if ctype == "number":
        # Confirm rows look numeric (reject VND-1001 style ids).
        from app_builder.services.operational_metrics_compute import _num

        sample = [_num(r.get(field)) for r in (rows or [])[:8]]
        return sum(1 for n in sample if n is not None) >= max(1, len(sample) // 2)
    return False


def _unique_values(rows: List[Dict[str, Any]], field: str, *, limit: int = 40) -> List[str]:
    seen: set = set()
    out: List[str] = []
    for row in rows:
        raw = row.get(field)
        if raw in (None, ""):
            continue
        text = str(raw).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
        if len(out) >= limit:
            break
    return out


def _mode_value(rows: List[Dict[str, Any]], field: str) -> str:
    from collections import Counter

    vals = [str(r.get(field)).strip() for r in rows if r.get(field) not in (None, "")]
    if not vals:
        return ""
    return Counter(vals).most_common(1)[0][0]


def _excel_all_columns(defn: Dict[str, Any], rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every uploaded sheet column — same order/headers as the table (numeric + categorical)."""
    allow_maintenance = _maintenance_context(defn)
    out: List[Dict[str, Any]] = []
    seen: set = set()

    def consider(col: Dict[str, Any]) -> None:
        field = str(col.get("field") or "")
        if not field or field in seen or _AGGREGATE_PREDICT_KEY.match(field):
            return
        if _MAINTENANCE_FIELD.search(field) and not allow_maintenance:
            return
        if _OBSERVABILITY_KPI_FIELD.search(field):
            return
        header = str(col.get("header") or field.replace("_", " ").title())
        ctype = str(col.get("type") or "")
        numeric = _column_is_numeric(field, header, ctype, rows)
        entry: Dict[str, Any] = {
            "key": field,
            "label": header,
            "unit": _unit_for_field(field, header) if numeric else "",
            "inputType": "number" if numeric else "select",
        }
        if not numeric:
            options = _unique_values(rows, field)
            entry["options"] = options
            if not options:
                entry["inputType"] = "text"
        seen.add(field)
        out.append(entry)

    for ds in get_source_datasets(defn):
        for col in ds.get("columns") or []:
            if isinstance(col, dict):
                consider(col)
    if out:
        return out
    for page in defn.get("pages") or []:
        if not isinstance(page, dict):
            continue
        for block in page.get("blocks") or []:
            if not isinstance(block, dict) or block.get("type") != "dataTable":
                continue
            for col in block.get("columns") or []:
                if isinstance(col, dict):
                    consider(col)
            if out:
                return out
    return out


def build_predict_config(defn: Dict[str, Any]) -> Dict[str, Any]:
    """Prediction inputs: all uploaded columns (user picks target), else KPI/table fields."""
    rows: List[Dict[str, Any]] = _source_rows(defn)
    fields: List[Dict[str, Any]] = []
    seen: set = set()
    allow_maintenance = _maintenance_context(defn)
    upload_app = _is_upload_app(defn)

    # Upload apps: every Excel column (order + headers match the sheet/table).
    if upload_app:
        fields = _excel_all_columns(defn, rows)

    if not fields:
        for page in defn.get("pages") or []:
            if not isinstance(page, dict):
                continue
            for block in page.get("blocks") or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "kpiRow" and not upload_app:
                    for item in block.get("items") or []:
                        if not isinstance(item, dict):
                            continue
                        key = str(item.get("valueKey") or "")
                        label = str(item.get("label") or key.replace("_", " ").title())
                        _append_field(
                            fields,
                            seen,
                            key,
                            label,
                            _unit_for_field(key, label),
                            allow_maintenance=allow_maintenance,
                        )
                if block.get("type") == "dataTable":
                    for col in block.get("columns") or []:
                        if not isinstance(col, dict):
                            continue
                        field = str(col.get("field") or "")
                        header = str(col.get("header") or field.replace("_", " ").title())
                        if not _field_is_predictable(field, header, str(col.get("type") or ""), rows):
                            continue
                        _append_field(
                            fields,
                            seen,
                            field,
                            header,
                            _unit_for_field(field, header),
                            allow_maintenance=allow_maintenance,
                        )
        if not fields:
            for ds in get_source_datasets(defn):
                for col in ds.get("columns") or []:
                    if not isinstance(col, dict):
                        continue
                    field = str(col.get("field") or "")
                    header = str(col.get("header") or field.replace("_", " ").title())
                    if not _field_is_predictable(field, header, str(col.get("type") or ""), rows):
                        continue
                    _append_field(
                        fields,
                        seen,
                        field,
                        header,
                        _unit_for_field(field, header),
                        allow_maintenance=allow_maintenance,
                    )

    # Prefer a rate/measure column as default target when present.
    default_target = ""
    for preferred in (
        "on_time_delivery_pct",
        "defect_rate_pct",
        "annual_spend_inr_lakh",
        "spend",
        "quantity_on_hand",
    ):
        if any(f.get("key") == preferred for f in fields):
            default_target = preferred
            break
    if not default_target:
        default_target = fields[0]["key"] if fields else ""

    baseline: Dict[str, Any] = {}
    for f in fields:
        key = str(f["key"])
        if str(f.get("inputType") or "number") == "number":
            avg = round(_avg_from_rows(rows, key), 4) if rows else 0.0
            baseline[key] = avg or _kpi_number(defn, key) or _default_baseline(key, str(f.get("label") or ""))
        else:
            baseline[key] = _mode_value(rows, key) if rows else ""

    return {
        "version": 1,
        "targetField": default_target,
        "fields": fields,
        "baseline": baseline,
        "description": (
            "Choose any column from your uploaded file to predict. "
            "Fill the other columns, then run Predict."
            if upload_app
            else "Choose a metric from this app. Inputs use the same labels as the dashboard."
        ),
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
