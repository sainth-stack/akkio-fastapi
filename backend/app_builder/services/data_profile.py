"""Infer column roles and blueprint kind from uploaded tabular rows."""
from __future__ import annotations

import re
from typing import Any, Dict, List

from app_builder.services.operational_metrics_compute import _num


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (s or "").lower()).strip("_")


_ID_RE = re.compile(r"^(?:.*_)?id$|^id$|_id$|_number$|_no$|^sku$", re.I)
_DATE_RE = re.compile(r"date|_at$|timestamp|occurred|ordered|created|updated", re.I)
_MEASURE_RE = re.compile(
    r"spend|amount|revenue|sales|total|value|qty|quantity|count|units|price|cost|"
    r"defect|yield|rate|pct|percent|score|rating|hours|downtime|mtbf|mttr|oee|lead_time",
    re.I,
)
_CATEGORY_RE = re.compile(r"risk|status|priority|category|segment|type|level|stage|region|warehouse", re.I)
_LABEL_RE = re.compile(r"name|title|description|vendor|customer|product|supplier|label", re.I)


def _infer_cell_type(values: List[Any]) -> str:
    numeric = 0
    seen = 0
    for v in values[:48]:
        if v in (None, ""):
            continue
        seen += 1
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            numeric += 1
        elif _num(v) is not None:
            numeric += 1
        elif isinstance(v, str) and re.match(r"20\d{2}-\d{2}", v.strip()):
            return "datetime"
    if seen and numeric >= max(1, int(seen * 0.7)):
        return "number"
    return "string"


def _role_for_column(field: str, header: str, values: List[Any]) -> str:
    blob = f"{field} {header}"
    if _DATE_RE.search(blob):
        return "date"
    if _ID_RE.search(field) or _ID_RE.search(header):
        return "identifier"
    ctype = _infer_cell_type(values)
    if _CATEGORY_RE.search(blob) and ctype == "string":
        return "category"
    if _LABEL_RE.search(blob) and ctype == "string":
        return "label"
    if ctype == "number":
        if re.search(r"pct|percent|rate|yield|oee", blob, re.I):
            return "rate"
        if re.search(r"spend|amount|revenue|price|cost|value", blob, re.I):
            return "currency"
        return "measure"
    if ctype == "string":
        uniq = {str(v).strip().lower() for v in values[:64] if str(v).strip()}
        if 2 <= len(uniq) <= 12:
            return "category"
        return "label"
    return "text"


def profile_columns(
    rows: List[Dict[str, Any]],
    column_defs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build a DataProfile stored on meta.dataProfile."""
    columns: List[Dict[str, Any]] = []
    for col in column_defs:
        if not isinstance(col, dict):
            continue
        field = str(col.get("field") or "")
        header = str(col.get("header") or field)
        if not field:
            continue
        values = [r.get(field) for r in rows if isinstance(r, dict)]
        role = _role_for_column(field, header, values)
        ctype = _infer_cell_type(values)
        columns.append(
            {
                "field": field,
                "header": header,
                "type": ctype,
                "role": role,
            }
        )

    measures = [c for c in columns if c["role"] in ("measure", "currency", "rate")]
    categories = [c for c in columns if c["role"] == "category"]
    labels = [c for c in columns if c["role"] == "label"]
    identifiers = [c for c in columns if c["role"] == "identifier"]
    dates = [c for c in columns if c["role"] == "date"]

    blueprint = "explorer"
    if dates and measures:
        blueprint = "timeseries"
    elif measures and (labels or categories or identifiers):
        blueprint = "scorecard"

    domain = "generic"
    fields_blob = " ".join(c["field"] for c in columns)
    if re.search(r"vendor|supplier", fields_blob, re.I):
        domain = "vendor"
    elif re.search(r"ticket|case_id|priority", fields_blob, re.I):
        domain = "support"
    elif re.search(r"sku|inventory|warehouse|reorder", fields_blob, re.I):
        domain = "inventory"
    elif re.search(r"po_|purchase|requisition", fields_blob, re.I):
        domain = "procurement"
    elif re.search(r"customer|churn", fields_blob, re.I):
        domain = "customer"

    primary_measure = measures[0]["field"] if measures else ""
    primary_category = categories[0]["field"] if categories else ""
    primary_label = labels[0]["field"] if labels else (identifiers[0]["field"] if identifiers else "")

    return {
        "version": 1,
        "rowCount": len(rows),
        "blueprint": blueprint,
        "domain": domain,
        "columns": columns,
        "primaryMeasure": primary_measure,
        "primaryCategory": primary_category,
        "primaryLabel": primary_label,
        "measures": [c["field"] for c in measures],
        "categories": [c["field"] for c in categories],
    }


def apply_column_types(column_defs: List[Dict[str, Any]], profile: Dict[str, Any]) -> List[Dict[str, Any]]:
    by_field = {str(c.get("field") or ""): c for c in profile.get("columns") or [] if isinstance(c, dict)}
    out: List[Dict[str, Any]] = []
    for col in column_defs:
        if not isinstance(col, dict):
            continue
        field = str(col.get("field") or "")
        patched = dict(col)
        info = by_field.get(field)
        if info:
            patched["type"] = info.get("type") or patched.get("type") or "string"
        out.append(patched)
    return out