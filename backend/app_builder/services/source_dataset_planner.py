"""Plan canonical source datasets per app (prompt-driven, not hardcoded KPI sheets)."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

SOURCE_PREFIX = "source_"

_PROCUREMENT_RE = re.compile(
    r"procurement|purchase order|purchase orders|\bpo\b|sourcing|requisition|"
    r"vendor spend|supplier contract|indirect spend",
    re.I,
)


def _is_procurement(ctx: str) -> bool:
    return bool(_PROCUREMENT_RE.search(ctx or ""))


def _is_material_inventory_ctx(ctx: str) -> bool:
    return bool(
        re.search(
            r"\bmaterials?\b|material management|inventory management|inventory\b|"
            r"\bstock\b|\bsku\b|warehouse|reorder|safety stock|stock-?out",
            ctx or "",
            re.I,
        )
    )


def _is_vendor_scorecard_ctx(ctx: str) -> bool:
    """Vendor performance / master prompts mention defect rates but are not QC inspection apps."""
    if not re.search(r"\bvendor\b|\bsupplier\b", ctx or "", re.I):
        return False
    if re.search(r"vendor management|vendor master|vendor scorecard|vendor performance", ctx or "", re.I):
        return True
    return bool(
        re.search(
            r"vendor_id|annual_spend|on_time_delivery|risk_level|vendor_rating",
            ctx or "",
            re.I,
        )
    )


def _prompt_explicit_quality(ctx: str) -> bool:
    if _is_vendor_scorecard_ctx(ctx):
        return False
    return bool(re.search(r"quality|defect|scrap|\byield\b|fpy|inspection|first pass", ctx or "", re.I))


def _is_vendor_procurement_ctx(ctx: str) -> bool:
    if not re.search(r"\bvendor\b|\bsupplier\b", ctx or "", re.I):
        return False
    return not _prompt_explicit_quality(ctx)


def _vendor_master_columns() -> List[Dict[str, str]]:
    return [
        {"field": "vendor_id", "header": "Vendor ID", "type": "string"},
        {"field": "vendor_name", "header": "Vendor", "type": "string"},
        {"field": "category", "header": "Category", "type": "string"},
        {"field": "location", "header": "Location", "type": "string"},
        {"field": "annual_spend_inr_lakh", "header": "Annual spend (₹ lakh)", "type": "number"},
        {"field": "purchase_orders", "header": "Purchase orders", "type": "number"},
        {"field": "on_time_delivery_pct", "header": "On-time delivery (%)", "type": "number"},
        {"field": "defect_rate_pct", "header": "Defect rate (%)", "type": "number"},
        {"field": "vendor_rating_out_of_5", "header": "Vendor rating", "type": "number"},
        {"field": "risk_level", "header": "Risk", "type": "string"},
    ]


def _columns_for_dataset_id(sid: str) -> List[Dict[str, str]]:
    if sid == "vendor_master":
        return _vendor_master_columns()
    if sid == "purchase_orders":
        return _procurement_columns()
    if sid == "inventory_items":
        return _inventory_columns()
    if sid == "quality_inspections":
        return _quality_event_columns()
    if sid == "maintenance_events":
        return _maintenance_event_columns()
    if sid == "operational_events":
        return _operations_event_columns()
    if sid == "sales_orders":
        return _retail_order_columns()
    return []


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (s or "").lower()).strip("_")


def _ctx(defn: Dict[str, Any], requirement: str = "", prd: str = "") -> str:
    meta = defn.get("meta") or {}
    parts = [
        requirement,
        prd,
        str(meta.get("domain") or ""),
        str(meta.get("description") or ""),
        str(meta.get("appName") or ""),
    ]
    for page in defn.get("pages") or []:
        parts.append(str(page.get("title") or ""))
        parts.append(str(page.get("subtitle") or ""))
    return " ".join(parts).lower()


def _data_ctx(defn: Dict[str, Any], requirement: str = "") -> str:
    """Context for dataset routing and seeding — user prompt only (not PRD or LLM page copy)."""
    return (requirement or "").strip().lower()


def _column_type(field: str, header: str) -> str:
    f = f"{field} {header}".lower()
    if any(k in f for k in ("date", "time", "at", "timestamp", "occurred")):
        return "datetime"
    if any(k in f for k in ("hours", "mtbf", "mttr", "downtime", "qty", "count", "output", "load", "oee", "pct", "rate")):
        return "number"
    return "string"


def _cols_from_table_block(block: Dict[str, Any]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for col in block.get("columns") or []:
        if not isinstance(col, dict):
            continue
        field = str(col.get("field") or "").strip()
        if not field or field == "actions":
            continue
        header = str(col.get("header") or field.replace("_", " ").title())
        out.append({"field": field, "header": header, "type": _column_type(field, header)})
    return out


def _find_primary_table(defn: Dict[str, Any]) -> Tuple[Optional[str], List[Dict[str, str]]]:
    best: Tuple[Optional[str], List[Dict[str, str]]] = (None, [])
    for page in defn.get("pages") or []:
        if not isinstance(page, dict):
            continue
        pid = str(page.get("id") or "")
        for block in page.get("blocks") or []:
            if not isinstance(block, dict) or block.get("type") != "dataTable":
                continue
            cols = _cols_from_table_block(block)
            if len(cols) >= len(best[1]):
                best = (pid, cols)
    return best


def _maintenance_event_columns() -> List[Dict[str, str]]:
    from app_builder.services.prd_driven_layout import _maintenance_analytics_columns

    cols = _maintenance_analytics_columns()
    return [
        {
            "field": c["field"],
            "header": c.get("header") or c["field"],
            "type": _column_type(c["field"], str(c.get("header") or "")),
        }
        for c in cols
    ]


def _quality_event_columns() -> List[Dict[str, str]]:
    return [
        {"field": "inspection_id", "header": "Inspection ID", "type": "string"},
        {"field": "production_line", "header": "Production line", "type": "string"},
        {"field": "product", "header": "Product", "type": "string"},
        {"field": "units_inspected", "header": "Units inspected", "type": "number"},
        {"field": "units_passed", "header": "Units passed", "type": "number"},
        {"field": "defect_count", "header": "Defect count", "type": "number"},
        {"field": "scrap_units", "header": "Scrap units", "type": "number"},
        {"field": "first_pass_yield_pct", "header": "First pass yield (%)", "type": "number"},
        {"field": "defect_rate_pct", "header": "Defect rate (%)", "type": "number"},
        {"field": "shift", "header": "Shift", "type": "string"},
        {"field": "inspected_at", "header": "Inspected at", "type": "datetime"},
    ]


def _retail_order_columns() -> List[Dict[str, str]]:
    return [
        {"field": "order_id", "header": "Order ID", "type": "string"},
        {"field": "customer_id", "header": "Customer ID", "type": "string"},
        {"field": "product_name", "header": "Product", "type": "string"},
        {"field": "quantity", "header": "Quantity", "type": "number"},
        {"field": "unit_price", "header": "Unit price", "type": "number"},
        {"field": "order_total", "header": "Order total", "type": "number"},
        {"field": "status", "header": "Status", "type": "string"},
        {"field": "ordered_at", "header": "Ordered at", "type": "datetime"},
    ]


def _operations_event_columns() -> List[Dict[str, str]]:
    """Generic manufacturing / logistics operations columns (not maintenance-specific)."""
    return [
        {"field": "event_id", "header": "Event ID", "type": "string"},
        {"field": "department", "header": "Department", "type": "string"},
        {"field": "process", "header": "Process", "type": "string"},
        {"field": "output_units", "header": "Output units", "type": "number"},
        {"field": "cycle_time_min", "header": "Cycle time (min)", "type": "number"},
        {"field": "efficiency_pct", "header": "Efficiency (%)", "type": "number"},
        {"field": "status", "header": "Status", "type": "string"},
        {"field": "occurred_at", "header": "Date", "type": "datetime"},
    ]


def _logistics_columns() -> List[Dict[str, str]]:
    return [
        {"field": "shipment_id", "header": "Shipment ID", "type": "string"},
        {"field": "carrier", "header": "Carrier", "type": "string"},
        {"field": "origin", "header": "Origin", "type": "string"},
        {"field": "destination", "header": "Destination", "type": "string"},
        {"field": "quantity", "header": "Quantity", "type": "number"},
        {"field": "weight_kg", "header": "Weight (kg)", "type": "number"},
        {"field": "transit_days", "header": "Transit days", "type": "number"},
        {"field": "cost_usd", "header": "Cost (USD)", "type": "number"},
        {"field": "status", "header": "Status", "type": "string"},
        {"field": "shipped_at", "header": "Shipped at", "type": "datetime"},
    ]


def _column_fields(cols: List[Dict[str, Any]]) -> set:
    return {str(c.get("field") or "") for c in cols if isinstance(c, dict)}


def _columns_match_quality(cols: List[Dict[str, Any]]) -> bool:
    f = _column_fields(cols)
    return bool(f & {"first_pass_yield_pct", "defect_rate_pct", "units_inspected", "inspection_id"})


def _columns_match_maintenance(cols: List[Dict[str, Any]]) -> bool:
    f = _column_fields(cols)
    return bool(f & {"work_order_id", "mtbf_hours", "mttr_hours", "downtime_hours"})


def _domain_flags(ctx: str) -> Tuple[bool, bool, bool, bool]:
    is_procurement = _is_procurement(ctx)
    is_quality = bool(re.search(r"quality|defect|scrap|\byield\b|fpy|inspection|first pass", ctx))
    is_maint = bool(
        re.search(r"maintenance|mtbf|mttr|work order|downtime|equipment|\boee\b", ctx)
    )
    is_retail = bool(re.search(r"retail|ecommerce|shop|store|cart|order line", ctx))
    return is_procurement, is_quality, is_maint, is_retail


def _is_operations_or_logistics(ctx: str) -> bool:
    """True when the prompt is about generic operations / logistics (not quality/maint/procurement)."""
    return bool(re.search(
        r"\boperations?\b|\blogistics?\b|\bsupply chain\b|\bwarehouse.{0,20}op|\bmanufacturing.{0,20}op"
        r"|\bfleet\b|\bshipment\b|\bcarrier\b|\btransit\b|\bdispatch\b",
        ctx,
    ))


def _columns_match_procurement(table_cols: List[Dict[str, str]]) -> bool:
    fields = _column_fields(table_cols)
    return bool(fields & {"po_number", "order_value", "vendor"})


def _columns_match_vendor_master(table_cols: List[Dict[str, Any]]) -> bool:
    fields = _column_fields(table_cols)
    if "vendor_id" in fields:
        return True
    if "vendor_name" not in fields:
        return False
    return bool(fields & {"annual_spend_inr_lakh", "annual_spend", "on_time_delivery_pct", "risk_level"})


def _pick_columns_for_context(
    table_cols: List[Dict[str, str]],
    ctx: str,
) -> List[Dict[str, str]]:
    is_procurement, is_quality, is_maint, is_retail = _domain_flags(ctx)
    is_inventory = _is_material_inventory_ctx(ctx) or bool(re.search(r"inventory|stock|sku|warehouse|reorder", ctx))
    if is_procurement and not is_retail and not is_quality:
        if not _columns_match_procurement(table_cols):
            return _procurement_columns()
    if _is_vendor_procurement_ctx(ctx) and not is_retail:
        if not _columns_match_procurement(table_cols):
            return _procurement_columns()
    if is_inventory and not is_retail and not (_prompt_explicit_quality(ctx) and is_quality) and not is_procurement:
        if "quantity_on_hand" not in _column_fields(table_cols) and "sku" not in _column_fields(table_cols):
            return _inventory_columns()
    if _prompt_explicit_quality(ctx) and is_quality and not is_maint:
        if not _columns_match_quality(table_cols):
            return _quality_event_columns()
    if is_maint and not is_quality:
        if not _columns_match_maintenance(table_cols):
            return _maintenance_event_columns()
    if is_retail and not is_maint:
        if "order_id" not in _column_fields(table_cols):
            return _retail_order_columns()
    return table_cols


def _existing_datasets_mismatch(defn: Dict[str, Any], ctx: str) -> bool:
    existing = get_source_datasets(defn)
    if not existing or not isinstance(existing[0], dict):
        return False
    cols = existing[0].get("columns") or []
    is_procurement, is_quality, is_maint, _ = _domain_flags(ctx)
    is_inventory = _is_material_inventory_ctx(ctx) or bool(re.search(r"inventory|stock|sku|warehouse|reorder", ctx))
    if is_procurement and not is_maint and not is_quality:
        proc_fields = _column_fields(_procurement_columns())
        have = _column_fields(cols)
        if have and not (have & proc_fields):
            return True
    if is_inventory and not is_maint and not is_quality and not is_procurement:
        inv_fields = _column_fields(_inventory_columns())
        have = _column_fields(cols)
        if have and not (have & inv_fields):
            return True
    if is_inventory and _columns_match_quality(cols) and not _prompt_explicit_quality(ctx):
        return True
    if is_quality and not is_maint and _columns_match_maintenance(cols) and not _columns_match_quality(cols):
        return True
    if is_maint and not is_quality and _columns_match_quality(cols) and not _columns_match_maintenance(cols):
        return True
    return False


def infer_source_datasets(
    defn: Dict[str, Any],
    *,
    requirement: str = "",
    prd: str = "",
) -> List[Dict[str, Any]]:
    """
    Derive 1–2 source tables from PRD + page blocks (agent can replace this later).
    """
    ctx = _data_ctx(defn, requirement)
    existing = (defn.get("meta") or {}).get("sourceDatasets")
    if isinstance(existing, list) and existing and not _existing_datasets_mismatch(defn, ctx):
        return existing

    from app_builder.services.prompt_source_upload import (
        SOURCE_KEY,
        _field_name,
        extract_embedded_table_from_requirement,
    )

    embedded = extract_embedded_table_from_requirement(requirement or "")
    if embedded and embedded.get("rows"):
        used_fields: set = set()
        headers = [str(c).strip() for c in (embedded.get("columns") or []) if str(c).strip()]
        column_defs = []
        for i, header in enumerate(headers):
            field = _field_name(header, used_fields, i)
            column_defs.append(
                {"field": field, "header": header, "type": _column_type(field, header)},
            )
        return [
            {
                "id": "uploaded_template",
                "dataKey": SOURCE_KEY,
                "title": "Prompt data",
                "description": "Rows and columns from the user prompt (single source of truth).",
                "columns": column_defs,
            }
        ]

    page_id, table_cols = _find_primary_table(defn)

    llm_authored = "llm" in str((defn.get("meta") or {}).get("generatedBy") or "").lower()
    if table_cols:
        if not llm_authored:
            table_cols = _pick_columns_for_context(table_cols, ctx)
        # For LLM-authored apps, derive the sid from the actual context (not column sniffing)
        # so an inventory prompt never gets labelled maintenance_events.
        is_procurement, is_quality, is_maint, is_retail = _domain_flags(ctx)
        is_material = _is_material_inventory_ctx(ctx)
        is_inventory = bool(re.search(r"inventory|stock|sku|warehouse|reorder", ctx)) or is_material
        is_vendor = bool(re.search(r"vendor|supplier", ctx))
        is_supply_chain = bool(re.search(r"supply.chain|purchase.order|\bpo\b|procurement|sourcing", ctx))
        is_ops_logistics = _is_operations_or_logistics(ctx)
        explicit_quality = _prompt_explicit_quality(ctx)
        if llm_authored:
            # Requirement keywords win over whatever inspection-shaped columns the LLM wrote.
            if _columns_match_vendor_master(table_cols) or (
                _is_vendor_scorecard_ctx(ctx) and is_vendor and not explicit_quality
            ):
                sid = "vendor_master"
            elif is_supply_chain or _is_vendor_procurement_ctx(ctx):
                sid = "purchase_orders"
            elif is_inventory and not explicit_quality:
                sid = "inventory_items"
            elif explicit_quality and is_quality and not is_ops_logistics:
                sid = "quality_inspections"
            elif is_retail:
                sid = "sales_orders"
            elif is_maint and not is_ops_logistics:
                sid = "maintenance_events"
            elif is_ops_logistics:
                sid = "operational_events"
            else:
                sid = "operational_records"
        else:
            sid = "operational_records"
            if is_procurement and not is_quality and not is_maint:
                sid = "purchase_orders"
            elif is_maint and not is_quality:
                sid = "maintenance_events"
            elif is_quality and not is_maint and not is_procurement:
                sid = "quality_inspections"
            elif is_retail:
                sid = "sales_orders"
            elif _columns_match_procurement(table_cols):
                sid = "purchase_orders"
            elif _columns_match_quality(table_cols):
                sid = "quality_inspections"
            elif _columns_match_maintenance(table_cols):
                sid = "maintenance_events"
        canonical_cols = _columns_for_dataset_id(sid) or table_cols
        if llm_authored and canonical_cols:
            if sid == "vendor_master" and not _columns_match_vendor_master(table_cols):
                table_cols = canonical_cols
            elif sid != "vendor_master":
                table_cols = canonical_cols
        titles = {
            "vendor_master": "Vendor scorecard",
            "inventory_items": "Material & inventory records",
            "purchase_orders": "Purchase orders & vendors",
            "quality_inspections": "Quality inspection records",
            "operational_events": "Operations records",
            "maintenance_events": "Maintenance events",
        }
        return [
            {
                "id": sid,
                "dataKey": f"{SOURCE_PREFIX}{sid}",
                "title": titles.get(sid, "Operational records"),
                "description": "Enter one row per record. Dashboard KPIs, analytics tables, and charts are computed from this data.",
                "columns": table_cols,
            }
        ]

    if re.search(r"\bsap\b|similar ticket|service ticket", ctx):
        from app_builder.services.sap_similar_tickets import sap_ticket_columns

        cols = sap_ticket_columns()
        return [
            {
                "id": "sap_tickets",
                "dataKey": f"{SOURCE_PREFIX}sap_tickets",
                "title": "SAP service tickets",
                "description": "One row per incident. New tickets appear at the top; use Similar Tickets to match history.",
                "columns": cols,
            }
        ]

    if re.search(r"maintenance|mtbf|mttr|work order|downtime|equipment", ctx):
        cols = _maintenance_event_columns()
        return [
            {
                "id": "maintenance_events",
                "dataKey": f"{SOURCE_PREFIX}maintenance_events",
                "title": "Maintenance & downtime events",
                "description": "One row per work order or downtime event. KPIs are calculated automatically.",
                "columns": cols,
            }
        ]

    if _is_procurement(ctx):
        return [
            {
                "id": "purchase_orders",
                "dataKey": f"{SOURCE_PREFIX}purchase_orders",
                "title": "Purchase orders & requisitions",
                "description": (
                    "One row per PO or requisition. Spend, cycle time, and vendor KPIs "
                    "are calculated from this sheet."
                ),
                "columns": _procurement_columns(),
            }
        ]

    if _is_material_inventory_ctx(ctx) and not _is_procurement(ctx) and not _prompt_explicit_quality(ctx):
        return [
            {
                "id": "inventory_items",
                "dataKey": f"{SOURCE_PREFIX}inventory_items",
                "title": "Material & inventory records",
                "description": "One row per SKU/location. Stock value, availability, and shortage KPIs are calculated from this sheet.",
                "columns": _inventory_columns(),
            }
        ]

    if _is_vendor_scorecard_ctx(ctx) and not _is_procurement(ctx):
        return [
            {
                "id": "vendor_master",
                "dataKey": f"{SOURCE_PREFIX}vendor_master",
                "title": "Vendor scorecard",
                "description": "One row per vendor. Spend, delivery, defect, and risk KPIs are calculated from this sheet.",
                "columns": _vendor_master_columns(),
            }
        ]

    if _is_vendor_procurement_ctx(ctx) and not _is_procurement(ctx):
        return [
            {
                "id": "purchase_orders",
                "dataKey": f"{SOURCE_PREFIX}purchase_orders",
                "title": "Purchase orders & vendors",
                "description": "One row per PO. Spend, lead time, and open PO KPIs are calculated from this sheet.",
                "columns": _procurement_columns(),
            }
        ]

    if _prompt_explicit_quality(ctx) and re.search(r"quality|defect|scrap|\byield\b|fpy|inspection", ctx) and not _is_procurement(ctx):
        return [
            {
                "id": "quality_inspections",
                "dataKey": f"{SOURCE_PREFIX}quality_inspections",
                "title": "Quality inspection records",
                "description": "One row per inspection lot. Yield and defect KPIs are calculated from this sheet.",
                "columns": _quality_event_columns(),
            }
        ]

    if re.search(r"inventory|stock|sku|warehouse", ctx) and not _is_procurement(ctx):
        return [
            {
                "id": "inventory_items",
                "dataKey": f"{SOURCE_PREFIX}inventory_items",
                "title": "Inventory levels",
                "description": "One row per SKU/location. Stock KPIs are calculated from this sheet.",
                "columns": _inventory_columns(),
            }
        ]

    if re.search(r"retail|ecommerce|shop|store|cart", ctx):
        return [
            {
                "id": "sales_orders",
                "dataKey": f"{SOURCE_PREFIX}sales_orders",
                "title": "Sales order lines",
                "description": "One row per order line. Revenue and order KPIs are calculated from this sheet.",
                "columns": _retail_order_columns(),
            }
        ]

    # Operations / logistics — must come before the generic maintenance fallback so a
    # "manufacturing operations department" prompt does not land on maintenance columns.
    if _is_operations_or_logistics(ctx) and not re.search(r"maintenance|mtbf|mttr|work order|downtime", ctx):
        is_logistics = bool(re.search(r"\blogistics?\b|\bshipment\b|\bcarrier\b|\btransit\b|\bdispatch\b|\bfleet\b", ctx))
        cols = _logistics_columns() if is_logistics else _operations_event_columns()
        return [
            {
                "id": "operational_events",
                "dataKey": f"{SOURCE_PREFIX}operational_events",
                "title": "Logistics records" if is_logistics else "Operations records",
                "description": "One row per event or shipment. KPIs, charts, and tables are computed from these rows.",
                "columns": cols,
            }
        ]

    cols = _maintenance_event_columns() if re.search(r"maintenance|mtbf|mttr|work order|downtime", ctx) else [
        {"field": "record_id", "header": "Record", "type": "string"},
        {"field": "name", "header": "Name", "type": "string"},
        {"field": "category", "header": "Category", "type": "string"},
        {"field": "status", "header": "Status", "type": "string"},
        {"field": "amount", "header": "Amount", "type": "number"},
        {"field": "recorded_at", "header": "Recorded", "type": "datetime"},
    ]
    return [
        {
            "id": "operational_events",
            "dataKey": f"{SOURCE_PREFIX}operational_events",
            "title": "Operational events",
            "description": "Source records for this app. Metrics on dashboards are computed from these rows.",
            "columns": cols,
        }
    ]


def get_source_datasets(defn: Dict[str, Any]) -> List[Dict[str, Any]]:
    meta = defn.get("meta") or {}
    raw = meta.get("sourceDatasets")
    return list(raw) if isinstance(raw, list) else []


def ensure_source_datasets_on_definition(
    defn: Dict[str, Any],
    *,
    requirement: str = "",
    prd: str = "",
) -> Dict[str, Any]:
    out = dict(defn)
    meta = dict(out.get("meta") or {})
    datasets = infer_source_datasets(out, requirement=requirement, prd="")
    meta["sourceDatasets"] = datasets
    meta.setdefault("dataModel", "source_compute_v1")
    meta["dataTruth"] = meta.get("dataTruth") or "prompt"
    out["meta"] = meta
    return out


def list_source_import_targets(defn: Dict[str, Any]) -> List[Dict[str, str]]:
    targets: List[Dict[str, str]] = []
    for ds in get_source_datasets(defn):
        if not isinstance(ds, dict):
            continue
        dk = str(ds.get("dataKey") or "")
        if not dk:
            continue
        targets.append(
            {
                "dataKey": dk,
                "blockType": "sourceTable",
                "pageId": "",
                "label": str(ds.get("title") or ds.get("id") or dk),
            }
        )
    return targets


def _procurement_columns() -> List[Dict[str, str]]:
    return [
        {"field": "po_number", "header": "PO #", "type": "string"},
        {"field": "vendor", "header": "Vendor", "type": "string"},
        {"field": "category", "header": "Category", "type": "string"},
        {"field": "status", "header": "Status", "type": "string"},
        {"field": "order_value", "header": "PO value (USD)", "type": "number"},
        {"field": "lines", "header": "Lines", "type": "number"},
        {"field": "lead_time_days", "header": "Lead time (days)", "type": "number"},
        {"field": "ordered_at", "header": "Ordered", "type": "datetime"},
    ]


def _inventory_columns() -> List[Dict[str, str]]:
    return [
        {"field": "sku", "header": "SKU", "type": "string"},
        {"field": "product_name", "header": "Product", "type": "string"},
        {"field": "warehouse", "header": "Warehouse", "type": "string"},
        {"field": "quantity_on_hand", "header": "Qty on hand", "type": "number"},
        {"field": "reorder_point", "header": "Reorder point", "type": "number"},
        {"field": "unit_cost", "header": "Unit cost", "type": "number"},
        {"field": "status", "header": "Status", "type": "string"},
        {"field": "last_counted_at", "header": "Last counted", "type": "datetime"},
    ]


def align_llm_tables_to_canonical_source(
    defn: Dict[str, Any],
    *,
    requirement: str = "",
    prd: str = "",
    seed_if_missing: bool = True,
) -> Dict[str, Any]:
    """Point dashboard tables and source rows at the dataset implied by the prompt, not LLM inspection drift."""
    meta = dict(defn.get("meta") or {})
    ds = str(meta.get("dataSource") or "").lower()
    if ds in {"upload", "prompt"} or str(meta.get("dataTruth") or "").lower() == "prompt":
        return defn
    from app_builder.services.prompt_source_upload import extract_embedded_table_from_requirement

    if extract_embedded_table_from_requirement(requirement):
        return defn
    if "llm" not in str(meta.get("generatedBy") or "").lower():
        return defn

    out = dict(defn)
    datasets = infer_source_datasets(out, requirement=requirement, prd="")
    if not datasets:
        return out
    ds = datasets[0]
    dk = str(ds.get("dataKey") or "")
    cols = ds.get("columns") or []
    if not dk or not cols:
        return out

    meta["sourceDatasets"] = datasets
    out["meta"] = meta
    bag = dict(out.get("data") or out.get("mock") or {})

    for stale in list(bag.keys()):
        sk = str(stale)
        if sk.startswith(SOURCE_PREFIX) and sk != dk:
            bag.pop(stale, None)

    from app_builder.services.source_data_seeder import ensure_definition_seed_salt, seed_rows_for_dataset
    from app_builder.services.source_data_constants import DEFAULT_SOURCE_SEED_ROWS

    if seed_if_missing and (not isinstance(bag.get(dk), list) or not bag.get(dk)):
        seed_salt = ensure_definition_seed_salt(out)
        bag[dk] = seed_rows_for_dataset(
            ds, row_count=DEFAULT_SOURCE_SEED_ROWS, human_headers=False, seed_salt=seed_salt,
        )

    from app_builder.services.page_layout_intent import resolve_dashboard_page_id

    page_tuples = [(str(p.get("id") or ""), str(p.get("title") or "")) for p in out.get("pages") or [] if isinstance(p, dict)]
    nav_ids = [str(n.get("pageId") or "") for n in out.get("navigation") or [] if isinstance(n, dict)]
    dash_id = resolve_dashboard_page_id(page_tuples, nav_ids)

    table_title = str(ds.get("title") or "Records")
    for page in out.get("pages") or []:
        if not isinstance(page, dict):
            continue
        pid = str(page.get("id") or "")
        blocks = []
        for block in page.get("blocks") or []:
            if not isinstance(block, dict):
                blocks.append(block)
                continue
            if block.get("type") != "dataTable":
                blocks.append(block)
                continue
            if pid == dash_id:
                blocks.append({
                    **block,
                    "dataKey": dk,
                    "title": table_title,
                    "columns": cols,
                    "searchable": True,
                })
            # non-dashboard tables stripped later by enforce_page_role_blocks
        page["blocks"] = blocks

    # Mirror seeded rows on dashboard table dataKeys that are not the source key
    for page in out.get("pages") or []:
        if not isinstance(page, dict) or str(page.get("id") or "") != dash_id:
            continue
        for block in page.get("blocks") or []:
            if isinstance(block, dict) and block.get("type") == "dataTable":
                bag[str(block.get("dataKey") or dk)] = list(bag.get(dk) or [])

    out["data"] = bag
    out.pop("mock", None)
    return out


def build_template_sheets(
    defn: Dict[str, Any],
    *,
    row_count: int | None = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Excel sheets: human headers + moderate sample rows only (not live uploaded data)."""
    from app_builder.services.source_data_constants import TEMPLATE_SAMPLE_ROWS
    from app_builder.services.source_data_seeder import ensure_definition_seed_salt, seed_rows_for_dataset

    sample_rows = row_count if row_count is not None else TEMPLATE_SAMPLE_ROWS
    work = dict(defn)
    seed_salt = ensure_definition_seed_salt(work)
    sheets: Dict[str, List[Dict[str, Any]]] = {}
    for ds in get_source_datasets(defn):
        if not isinstance(ds, dict):
            continue
        dk = str(ds.get("dataKey") or "")
        cols = ds.get("columns") or []
        if not dk or not cols:
            continue
        sheet_name = dk.replace(SOURCE_PREFIX, "")[:31]
        bag = defn.get("data") if isinstance(defn.get("data"), dict) else {}
        if not bag and isinstance(defn.get("mock"), dict):
            bag = defn.get("mock") or {}
        live = bag.get(dk) if isinstance(bag.get(dk), list) else None
        if live:
            header_for = {
                str(c.get("field") or ""): str(c.get("header") or c.get("field") or "")
                for c in cols
                if isinstance(c, dict)
            }
            sheets[sheet_name] = [
                {header_for.get(str(k), str(k)): v for k, v in row.items()}
                if isinstance(row, dict)
                else row
                for row in live
            ]
            continue
        sheets[sheet_name] = seed_rows_for_dataset(
            ds, row_count=sample_rows, human_headers=True, seed_salt=seed_salt
        )
    return sheets


def map_upload_row_to_fields(row: Dict[str, Any], columns: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Map spreadsheet headers (human labels) back to schema field keys."""
    out: Dict[str, Any] = {}
    header_to_field = {}
    for c in columns:
        field = str(c.get("field") or "")
        header = str(c.get("header") or field)
        header_to_field[header.lower().strip()] = field
        header_to_field[_slug(header)] = field
        header_to_field[field] = field
    for key, val in row.items():
        k = str(key).strip()
        field = header_to_field.get(k.lower()) or header_to_field.get(_slug(k))
        if field:
            out[field] = val
    return out
