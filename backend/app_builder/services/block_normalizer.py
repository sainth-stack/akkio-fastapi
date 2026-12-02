"""Normalize compact LLM blocks to full AppDefinition block shape (items, series, columns)."""
from __future__ import annotations

import re
from typing import Any, Dict, List

from app_builder.schemas.app_definition import AppDefinition

_KPI_COLORS = ("primary", "success", "warning", "info", "error")
_X_CANDIDATES = ("label", "name", "week", "shift", "hour", "date", "period")


def _humanize(key: str) -> str:
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", key.replace("_", " "))
    return s.title() if s else key


def _columns_from_rows(rows: Any) -> List[Dict[str, Any]]:
    """Derive table columns from LLM-authored data rows (data is source of truth)."""
    if isinstance(rows, list):
        for r in rows:
            if isinstance(r, dict) and r:
                return [{"field": str(k), "header": _humanize(str(k))} for k in r.keys()]
    return []


def _is_placeholder_field(field: str) -> bool:
    f = (field or "").strip().lower()
    return bool(re.match(r"^(col_?\d+|field_?\d+|column_?\d+)$", f))


def _is_placeholder_header(header: str) -> bool:
    h = re.sub(r"\*+", "", (header or "")).strip().lower()
    return bool(re.match(r"^(field|column|col)\s*\d+$", h))


def _infer_table_columns(block: Dict[str, Any], page_id: str, title: str, *, prd: str = "") -> List[Dict[str, Any]]:
    from app_builder.services.prd_driven_layout import _maintenance_analytics_columns

    blob = f"{prd} {page_id} {title} {block.get('title') or ''}".lower()
    from app_builder.services.source_dataset_planner import (
        _inventory_columns,
        _is_material_inventory_ctx,
        _is_vendor_procurement_ctx,
        _is_vendor_scorecard_ctx,
        _pick_columns_for_context,
        _procurement_columns,
        _prompt_explicit_quality,
        _vendor_master_columns,
    )

    picked = _pick_columns_for_context([{"field": "id", "header": "ID"}], blob)
    if picked and picked[0].get("field") != "id":
        return [{k: v for k, v in c.items() if k != "type"} for c in picked]

    is_inventory = _is_material_inventory_ctx(blob) or bool(re.search(r"inventory|stock|sku|warehouse|reorder", blob))
    is_maint = bool(
        re.search(r"maintenance|\bmtbf\b|\bmttr\b|work order|downtime|\boee\b|equipment", blob)
    )
    if _is_vendor_scorecard_ctx(blob) and not is_maint:
        return [{k: v for k, v in c.items() if k != "type"} for c in _vendor_master_columns()]
    if _is_vendor_procurement_ctx(blob) and not is_maint:
        return [{k: v for k, v in c.items() if k != "type"} for c in _procurement_columns()]
    if is_inventory and not is_maint:
        return _inventory_columns()
    is_vendor_quality = bool(
        re.search(r"vendor|supplier", blob) and _prompt_explicit_quality(blob)
    )
    if is_vendor_quality and not is_maint:
        return [
            {"field": "vendor", "header": "Vendor"},
            {"field": "inspection_lot", "header": "Inspection lot"},
            {"field": "defect_rate_pct", "header": "Defect rate (%)"},
            {"field": "yield_pct", "header": "Yield (%)"},
            {"field": "status", "header": "Status"},
        ]
    if re.search(r"procurement|purchase order|sourcing|requisition", blob) and not is_maint:
        return _procurement_columns()
    if is_maint or (
        re.search(r"manufacturing|operations", blob)
        and not is_vendor
        and not is_inventory
        and re.search(r"maintenance|mtbf|mttr|work order|downtime", blob)
    ):
        return _maintenance_analytics_columns()
    return [
        {"field": "id", "header": "ID"},
        {"field": "name", "header": "Name"},
        {"field": "status", "header": "Status"},
        {"field": "updated_at", "header": "Updated at"},
    ]


def _field_from_header(header: str, index: int) -> str:
    clean = re.sub(r"\*+", "", (header or "")).strip()
    slug = re.sub(r"[^a-z0-9]+", "_", clean.lower()).strip("_")
    return slug or f"field_{index}"


def _columns_are_invalid(columns: List[Dict[str, Any]]) -> bool:
    if not columns:
        return True
    for col in columns:
        if not isinstance(col, dict):
            return True
        repaired = _normalize_column_def(col, 0)
        field = str(repaired.get("field") or "")
        header = str(repaired.get("header") or "").strip()
        if (
            _is_placeholder_field(field)
            or _is_placeholder_header(header)
            or not header
            or header in ("**", "*")
        ):
            return True
    return False


def align_table_datasets_to_columns(defn: AppDefinition, *, llm_authored: bool = False) -> AppDefinition:
    """Ensure every table row uses column field keys with display-ready values (export + UI)."""
    from app_builder.services.generic_dataset_builder import _cell_value, _seed, _table_has_placeholders

    mock = dict(defn.mock or {})
    for page in defn.pages:
        new_blocks: List[Any] = []
        for block in page.blocks:
            if not isinstance(block, dict) or block.get("type") != "dataTable":
                new_blocks.append(block)
                continue
            block = repair_data_table_columns(block)
            dk = str(block.get("dataKey") or "")
            cols = block.get("columns") or []
            fields = [str(c.get("field")) for c in cols if isinstance(c, dict) and c.get("field")]
            headers = {str(c.get("field")): str(c.get("header") or "") for c in cols if isinstance(c, dict)}
            if _columns_are_invalid(cols):
                replacement = (
                    _columns_from_rows(mock.get(dk)) if llm_authored
                    else _infer_table_columns(block, page.id, page.title)
                )
                block = {**block, "columns": replacement}
                cols = block.get("columns") or []
                fields = [str(c.get("field")) for c in cols if isinstance(c, dict) and c.get("field")]
                headers = {str(c.get("field")): str(c.get("header") or "") for c in cols if isinstance(c, dict)}
            if llm_authored and dk and fields:
                from app_builder.services.generated_data_validation import validate_page_data

                validate_page_data([block], mock, page.id)
                new_blocks.append(block)
                continue
            if dk and fields:
                rng = _seed(dk)
                existing = mock.get(dk)
                rows = existing if isinstance(existing, list) else []
                sample = rows[0] if isinstance(rows, list) and rows and isinstance(rows[0], dict) else {}
                generic_row = isinstance(sample, dict) and set(sample.keys()) <= {"id", "name", "status", "updated_at"}
                need_rebuild = (
                    not rows
                    or _table_has_placeholders(rows)
                    or not isinstance(rows[0], dict)
                    or any(f not in rows[0] for f in fields)
                    or (generic_row and any(f not in ("id", "name", "status", "updated_at") for f in fields))
                )
                if need_rebuild:
                    mock[dk] = [
                        {f: _cell_value(f, i, rng, headers.get(f, "")) for f in fields}
                        for i in range(max(28, len(rows) if isinstance(rows, list) else 0))
                    ]
            new_blocks.append(block)
        page.blocks = new_blocks
    defn.mock = mock
    return defn


_MAINT_TABLE_FIELDS = {
    "work_order_id", "machine", "production_line", "equipment",
    "event_type", "root_cause", "downtime_hours", "mtbf_hours", "mttr_hours",
}


def _prompt_requests_maintenance(requirement: str, prd: str = "") -> bool:
    req = requirement or ""
    if re.search(r"maintenance|\bmtbf\b|\bmttr\b|work order|downtime|\boee\b", req, re.I):
        return True
    if re.search(
        r"inventory|warehouse|\bsku\b|reorder|safety stock|stock-?out|vendor|supplier|"
        r"inspection|defect|yield|procurement|purchase order|supply chain",
        req,
        re.I,
    ):
        return False
    return bool(re.search(r"maintenance|\bmtbf\b|\bmttr\b|work order|downtime|\boee\b", prd or "", re.I))


def apply_prompt_table_schema(
    defn: AppDefinition,
    *,
    requirement: str = "",
    prd: str = "",
) -> AppDefinition:
    """Replace default plant-maintenance tables when the prompt asks for another domain."""
    if _prompt_requests_maintenance(requirement, prd):
        return defn
    blob = f"{requirement}\n{prd}"
    columns = _infer_table_columns({}, "records", "Records", prd=blob)
    if not columns:
        return defn
    title = "Records"
    fields = {str(c.get("field")) for c in columns}
    if "sku" in fields or "quantity_on_hand" in fields:
        title = "Warehouse stock"
    elif "inspection_lot" in fields:
        title = "Inspection lots"
    elif "po_number" in fields:
        title = "Purchase orders"
    from app_builder.services.generic_dataset_builder import _cell_value, _seed

    mock = dict(defn.mock or {})
    for page in defn.pages:
        new_blocks: List[Any] = []
        for block in page.blocks:
            if not isinstance(block, dict) or block.get("type") != "dataTable":
                new_blocks.append(block)
                continue
            cols = block.get("columns") or []
            have = {str(c.get("field") or "") for c in cols if isinstance(c, dict)}
            off_domain = bool(have & _MAINT_TABLE_FIELDS) or str(block.get("title") or "").lower() == "recent maintenance events"
            if not off_domain:
                new_blocks.append(block)
                continue
            dk = str(block.get("dataKey") or f"table_{page.id}")
            rng = _seed(dk + (requirement or "")[:40])
            headers = {str(c.get("field")): str(c.get("header") or "") for c in columns}
            field_names = [str(c.get("field")) for c in columns if c.get("field")]
            mock[dk] = [
                {f: _cell_value(f, i, rng, headers.get(f, "")) for f in field_names}
                for i in range(16)
            ]
            new_blocks.append({**block, "title": title, "dataKey": dk, "columns": columns})
        page.blocks = new_blocks
    defn.mock = mock
    return defn


def repair_broken_data_table_blocks(defn: AppDefinition, *, prd: str = "", llm_authored: bool = False) -> AppDefinition:
    """Replace LLM placeholder columns (field_0) with domain-appropriate schemas on every page."""
    mock = defn.mock or {}
    for page in defn.pages:
        new_blocks: List[Any] = []
        for block in page.blocks:
            if not isinstance(block, dict) or block.get("type") != "dataTable":
                new_blocks.append(block)
                continue
            block = repair_data_table_columns(block)
            if _columns_are_invalid(block.get("columns") or []):
                if llm_authored:
                    block = {
                        **block,
                        "columns": _columns_from_rows(mock.get(str(block.get("dataKey") or ""))),
                    }
                else:
                    block = {
                        **block,
                        "columns": _infer_table_columns(block, page.id, page.title, prd=prd),
                    }
                    title_low = str(block.get("title") or "").lower()
                    blob = f"{prd} {page.title}".lower()
                    if re.search(r"maintenance|\bmtbf\b|\bmttr\b|work order|downtime", blob) and (
                        title_low.endswith("records") or title_low == f"{page.title.lower()} records"
                    ):
                        block["title"] = "Recent maintenance events"
            new_blocks.append(block)
        page.blocks = new_blocks
    return defn


def upgrade_maintenance_table_blocks(defn: AppDefinition, *, prd: str = "") -> AppDefinition:
    return repair_broken_data_table_blocks(defn, prd=prd)


def _normalize_column_def(col: Dict[str, Any], index: int) -> Dict[str, Any]:
    """LLM often emits { title, dataKey } with empty field/header — repair for UI + export."""
    title = re.sub(r"\*+", "", str(col.get("title") or col.get("header") or "")).strip()
    field = str(col.get("field") or col.get("dataKey") or "").strip()
    if not field and title:
        field = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    if not title and field:
        title = _humanize(field)
    if _is_placeholder_field(field) or _is_placeholder_header(title):
        if title and not _is_placeholder_header(title):
            field = _field_from_header(title, index)
        elif _is_placeholder_field(field):
            field = f"column_{index}"
    if not field:
        field = f"column_{index}"
    if not title or title in ("**", "*"):
        title = _humanize(field)
    align = col.get("align")
    variant = col.get("variant")
    out: Dict[str, Any] = {"field": field, "header": title}
    if align:
        out["align"] = align
    if variant:
        out["variant"] = variant
    return out


def repair_data_table_columns(block: Dict[str, Any]) -> Dict[str, Any]:
    b = dict(block)
    cols = b.get("columns")
    if not isinstance(cols, list):
        return b
    fixed: List[Dict[str, Any]] = []
    for i, col in enumerate(cols):
        if not isinstance(col, dict):
            continue
        fixed.append(_normalize_column_def(col, i))
    b["columns"] = fixed
    return b


def repair_table_mock_keys(defn: AppDefinition, *, llm_authored: bool = False) -> AppDefinition:
    from app_builder.services.generic_dataset_builder import _cell_value, _seed, _table_has_placeholders

    mock = dict(defn.mock or {})
    for page in defn.pages:
        new_blocks: List[Any] = []
        for block in page.blocks:
            if not isinstance(block, dict) or block.get("type") != "dataTable":
                new_blocks.append(block)
                continue
            block = repair_data_table_columns(block)
            new_blocks.append(block)
            dk = str(block.get("dataKey") or "")
            cols = block.get("columns") or []
            if _columns_are_invalid(cols):
                if llm_authored:
                    block["columns"] = _columns_from_rows(mock.get(dk))
                else:
                    block = {**block, "columns": _infer_table_columns(block, page.id, page.title)}
                cols = block.get("columns") or []
            fields = [str(c.get("field")) for c in cols if isinstance(c, dict) and c.get("field")]
            headers = {str(c.get("field")): str(c.get("header") or "") for c in cols if isinstance(c, dict)}
            if not dk or not fields or _columns_are_invalid(cols):
                continue
            rows = mock.get(dk)
            if not isinstance(rows, list):
                continue
            if llm_authored:
                continue
            if rows and not _table_has_placeholders(rows) and not _columns_are_invalid(cols):
                keys = list(rows[0].keys()) if isinstance(rows[0], dict) else []
                if keys == fields and not any(_is_placeholder_field(k) for k in keys):
                    continue
            rng = _seed(dk)
            rebuilt: List[Dict[str, Any]] = []
            for i, row in enumerate(rows if isinstance(rows, list) else []):
                old = row if isinstance(row, dict) else {}
                old_keys = list(old.keys())
                new_row: Dict[str, Any] = {}
                for j, f in enumerate(fields):
                    if f in old and not _is_placeholder_field(str(f)):
                        new_row[f] = old[f]
                    elif j < len(old_keys) and not _is_placeholder_field(str(old_keys[j])):
                        new_row[f] = old[old_keys[j]]
                    else:
                        new_row[f] = _cell_value(f, i, rng, headers.get(f, ""))
                rebuilt.append(new_row)
            if len(rebuilt) < 12:
                start = len(rebuilt)
                for i in range(start, 28):
                    rebuilt.append({f: _cell_value(f, i, rng, headers.get(f, "")) for f in fields})
            mock[dk] = rebuilt
        page.blocks = new_blocks
    defn.mock = mock
    return defn


def _mock_bag(defn: AppDefinition) -> Dict[str, Any]:
    return dict(defn.mock or {})


def normalize_block(block: Dict[str, Any], mock: Dict[str, Any], page_id: str) -> Dict[str, Any]:
    b = dict(block)
    btype = b.get("type")

    if btype == "kpiRow":
        items = b.get("items")
        if isinstance(items, list) and items:
            return b
        data_key = b.get("dataKey") or f"kpis_{page_id}"
        slice_ = mock.get(data_key)
        if not isinstance(slice_, dict) or isinstance(slice_, list):
            return b
        b["items"] = [
            {
                "label": _humanize(str(k)),
                "valueKey": str(k),
                "color": _KPI_COLORS[i % len(_KPI_COLORS)],
            }
            for i, k in enumerate(slice_.keys())
        ]
        return b

    if btype in ("lineChart", "barChart"):
        series = b.get("series")
        data_key = b.get("dataKey")
        rows = mock.get(data_key) if data_key else None
        if isinstance(series, list) and series:
            return b
        if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
            return b
        sample = rows[0]
        x_key = b.get("xAxisKey") or "label"
        if x_key not in sample:
            for cand in _X_CANDIDATES:
                if cand in sample:
                    x_key = cand
                    break
        b["xAxisKey"] = x_key
        b["series"] = [
            {"dataKey": k, "name": _humanize(k)}
            for k in sample.keys()
            if k != x_key
        ]
        return b

    if btype == "dataTable":
        b = repair_data_table_columns(b)
        columns = b.get("columns")
        if isinstance(columns, list) and columns:
            return b
        data_key = b.get("dataKey")
        rows = mock.get(data_key) if data_key else None
        if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
            return b
        fields = list(rows[0].keys())
        b["columns"] = [
            {
                "field": f,
                "header": _humanize(f),
                "align": "right" if isinstance(rows[0].get(f), (int, float)) else None,
            }
            for f in fields
        ]
        b.setdefault("searchable", True)
        return b

    return b


def normalize_app_definition_blocks(defn: AppDefinition, *, prd: str = "") -> AppDefinition:
    defn = repair_broken_data_table_blocks(defn, prd=prd)
    mock = _mock_bag(defn)
    for page in defn.pages:
        page.blocks = [
            normalize_block(b, mock, page.id) if isinstance(b, dict) else b
            for b in page.blocks
        ]
    defn = repair_table_mock_keys(defn)
    return defn
