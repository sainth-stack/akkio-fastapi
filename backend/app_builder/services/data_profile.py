"""Infer column roles and blueprint kind from uploaded tabular rows."""
from __future__ import annotations

import re
from typing import Any, Dict, List

from app_builder.services.operational_metrics_compute import _num


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (s or "").lower()).strip("_")


_ID_RE = re.compile(r"^(?:.*_)?id$|^id$|_id$|_number$|_no$|^sku$|^tag$", re.I)
_DATE_RE = re.compile(r"date|_at$|timestamp|occurred|ordered|created|updated|warranty|posted", re.I)
_CATEGORY_RE = re.compile(
    r"risk|status|priority|category|segment|type|level|stage|region|warehouse|component", re.I
)
_LABEL_RE = re.compile(r"name|title|description|vendor|customer|product|supplier|label|note", re.I)
_ATTRIBUTE_RE = re.compile(
    r"asset|tag|model|laptop|device|serial|warranty|email|phone|agent$|assigned", re.I
)
_TICKET_SCHEMA_RE = re.compile(r"ticket_id|case_id|incident_id|requester|assigned_agent", re.I)


def _values_look_like_datetime(values: List[Any]) -> bool:
    hits = 0
    seen = 0
    for v in values[:32]:
        if v in (None, ""):
            continue
        seen += 1
        text = str(v).strip()
        if re.match(r"20\d{2}-\d{2}", text) or re.match(r"\d{1,2}/\d{1,2}/20\d{2}", text):
            hits += 1
    return seen > 0 and hits >= max(1, int(seen * 0.6))


def _infer_cell_type(field: str, header: str, values: List[Any]) -> str:
    blob = f"{field} {header}"
    if _DATE_RE.search(blob) or _values_look_like_datetime(values):
        return "datetime"
    numeric = 0
    seen = 0
    for v in values[:48]:
        if v in (None, ""):
            continue
        seen += 1
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            numeric += 1
        elif _num(v) is not None and not _values_look_like_datetime([v]):
            numeric += 1
    if seen and numeric >= max(1, int(seen * 0.7)):
        return "number"
    return "string"


def _role_for_column(field: str, header: str, values: List[Any], *, ticket_table: bool) -> str:
    blob = f"{field} {header}"
    if ticket_table and re.search(r"warranty|expir", blob, re.I):
        return "attribute"
    if _DATE_RE.search(blob) or _values_look_like_datetime(values):
        return "date"
    if _ID_RE.search(field) or _ID_RE.search(header):
        return "identifier"
    if ticket_table and _ATTRIBUTE_RE.search(blob):
        return "attribute"
    ctype = _infer_cell_type(field, header, values)
    if _CATEGORY_RE.search(blob) and ctype == "string":
        return "category"
    if _LABEL_RE.search(blob) and ctype == "string":
        return "label"
    if ctype == "number":
        if ticket_table:
            return "attribute"
        if re.search(r"pct|percent|rate|yield|oee", blob, re.I):
            return "rate"
        if re.search(r"spend|amount|revenue|price|cost|value", blob, re.I):
            return "currency"
        return "measure"
    if ctype == "string":
        uniq = {str(v).strip().lower() for v in values[:64] if str(v).strip()}
        if 2 <= len(uniq) <= 16:
            return "category"
        return "label"
    return "text"


def _detect_ticket_table(fields_blob: str, columns: List[Dict[str, Any]]) -> bool:
    if _TICKET_SCHEMA_RE.search(fields_blob):
        return True
    has_status = any(c.get("role") == "category" and "status" in str(c.get("field") or "") for c in columns)
    has_ticket = any("ticket" in str(c.get("field") or "").lower() for c in columns)
    return has_ticket and has_status


def profile_columns(
    rows: List[Dict[str, Any]],
    column_defs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build a DataProfile stored on meta.dataProfile."""
    fields_blob_pre = " ".join(
        str(col.get("field") or col.get("header") or "") for col in column_defs if isinstance(col, dict)
    )
    likely_ticket = bool(_TICKET_SCHEMA_RE.search(fields_blob_pre))

    columns: List[Dict[str, Any]] = []
    for col in column_defs:
        if not isinstance(col, dict):
            continue
        field = str(col.get("field") or "")
        header = str(col.get("header") or field)
        if not field:
            continue
        values = [r.get(field) for r in rows if isinstance(r, dict)]
        role = _role_for_column(field, header, values, ticket_table=likely_ticket)
        ctype = _infer_cell_type(field, header, values)
        columns.append(
            {
                "field": field,
                "header": header,
                "type": "datetime" if role == "date" else ctype,
                "role": role,
            }
        )

    fields_blob = " ".join(c["field"] for c in columns)
    ticket_table = _detect_ticket_table(fields_blob, columns)

    measures = [c for c in columns if c["role"] in ("measure", "currency", "rate")]
    categories = [c for c in columns if c["role"] == "category"]
    labels = [c for c in columns if c["role"] == "label"]
    identifiers = [c for c in columns if c["role"] == "identifier"]
    dates = [c for c in columns if c["role"] == "date"]

    blueprint = "explorer"
    if ticket_table:
        blueprint = "support_tickets"
    elif dates and measures:
        blueprint = "timeseries"
    elif measures and (labels or categories or identifiers):
        blueprint = "scorecard"

    domain = "generic"
    # Inventory columns like stockout_incidents contain "incident" — do not treat as helpdesk.
    inventory_like = bool(
        re.search(
            r"sku|inventory|warehouse|reorder|stock_qty|stockout|aging_days|unit_cost",
            fields_blob,
            re.I,
        )
    )
    if ticket_table or (
        re.search(r"ticket|case_id|helpdesk|assigned_agent|requester", fields_blob, re.I)
        and not inventory_like
    ):
        domain = "support"
    elif re.search(r"vendor|supplier", fields_blob, re.I):
        domain = "vendor"
    elif inventory_like:
        domain = "inventory"
    elif re.search(r"po_|purchase|requisition", fields_blob, re.I):
        domain = "procurement"
    elif re.search(r"customer|churn", fields_blob, re.I):
        domain = "customer"

    if blueprint == "support_tickets":
        measures = []

    primary_measure = measures[0]["field"] if measures else ""
    primary_category = next(
        (c["field"] for c in columns if c["field"] in ("status", "priority", "category") and c["role"] == "category"),
        categories[0]["field"] if categories else "",
    )
    primary_label = labels[0]["field"] if labels else (identifiers[0]["field"] if identifiers else "")
    date_field = ""
    for pref in ("created_at", "opened_at", "reported_at", "submitted_at", "closed_at", "resolved_at"):
        for c in dates:
            if str(c.get("field") or "") == pref:
                date_field = pref
                break
        if date_field:
            break
    if not date_field and dates:
        non_warranty = [c for c in dates if "warranty" not in str(c.get("field") or "").lower()]
        date_field = (non_warranty[0]["field"] if non_warranty else dates[0]["field"])

    return {
        "version": 1,
        "rowCount": len(rows),
        "blueprint": blueprint,
        "domain": domain,
        "columns": columns,
        "primaryMeasure": primary_measure,
        "primaryCategory": primary_category,
        "primaryLabel": primary_label,
        "dateField": date_field,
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