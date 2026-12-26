"""Rows the user attaches to the builder prompt (CSV, Excel, or a pasted table).

Those rows are the dataset for every table, chart, and KPI, and for the
download template. Synthetic seed data is not mixed in.
"""
from __future__ import annotations

import io
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("app_builder.prompt_source_upload")

MAX_UPLOAD_ROWS = 2000
SOURCE_KEY = "source_uploaded_template"


def _split_line(line: str, delim: str) -> List[str]:
    if delim != ",":
        return [c.strip() for c in line.split(delim)]
    cells: List[str] = []
    current: List[str] = []
    quoted = False
    for ch in line:
        if ch == '"':
            quoted = not quoted
        elif ch == "," and not quoted:
            cells.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    cells.append("".join(current).strip())
    return cells


def _headers_look_like_data_columns(columns: List[str]) -> bool:
    """Reject '(Dashboard, Analytics, Reports)' prose splits — real sheets use field-like headers."""
    cleaned = [str(c or "").strip() for c in columns if str(c or "").strip()]
    if len(cleaned) < 3:
        return False
    ok = 0
    for h in cleaned:
        if len(h) > 64 or any(ch in h for ch in "()[]{}"):
            return False
        if " " in h and "_" not in h:
            return False
        slug = re.sub(r"[^a-z0-9_]+", "_", h.lower()).strip("_")
        if re.match(r"^[a-z][a-z0-9_]{1,48}$", slug):
            ok += 1
    return ok >= 3


def parse_delimited_table_text(text: str) -> Optional[Dict[str, Any]]:
    """Parse a CSV/TSV block (header + rows). Returns None if the text is not a table."""
    lines = [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]
    if len(lines) < 2:
        return None
    delim = "\t" if "\t" in lines[0] else ","
    columns = [c for c in _split_line(lines[0], delim) if c]
    if len(columns) < 1:
        return None
    rows: List[Dict[str, Any]] = []
    for line in lines[1:]:
        cells = _split_line(line, delim)
        if not any(c.strip() for c in cells):
            continue
        row = {col: _cell(cells[i] if i < len(cells) else "") for i, col in enumerate(columns)}
        if any(v != "" for v in row.values()):
            rows.append(row)
        if len(rows) >= MAX_UPLOAD_ROWS:
            break
    if not rows:
        return None
    return {"columns": columns[:40], "rows": rows}


def split_prompt_and_embedded_table(text: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    """
    Match frontend splitPromptAndTable: requirement text before the table; table is the dataset.
    Requires >=3 columns on header and first data row so comma-heavy sentences are not split.
    """
    lines = str(text or "").splitlines()
    for i in range(len(lines) - 1):
        use_tabs = "\t" in lines[i] and "\t" in lines[i + 1]
        delim = "\t" if use_tabs else ","
        headers = [c for c in _split_line(lines[i], delim) if c]
        header_cells = len(headers)
        next_cells = len([c for c in _split_line(lines[i + 1], delim) if c])
        if header_cells < 3 or abs(header_cells - next_cells) > 1:
            continue
        if not use_tabs and not _headers_look_like_data_columns(headers):
            continue
        table = parse_delimited_table_text("\n".join(lines[i:]))
        if not table or len(table.get("columns") or []) < 3:
            continue
        prompt = "\n".join(lines[:i]).strip()
        table["filename"] = "prompt-table.csv"
        return prompt, table
    return str(text or "").strip(), None


def extract_embedded_table_from_requirement(requirement: str) -> Optional[Dict[str, Any]]:
    _, table = split_prompt_and_embedded_table(requirement or "")
    return table


def merge_requirement_embedded_table(
    requirement: str,
    plan_json: Optional[Dict[str, Any]],
) -> Tuple[str, Dict[str, Any]]:
    """Strip an embedded table from the requirement and stash it on plan_json.source_upload."""
    plan = dict(plan_json or {})
    prompt_only, embedded_table = split_prompt_and_embedded_table(requirement or "")
    if not embedded_table:
        return requirement or "", plan
    req = prompt_only or requirement or ""
    if not (isinstance(plan.get("source_upload"), dict) and plan["source_upload"].get("rows")):
        plan["source_upload"] = embedded_table
    return req, plan


def apply_prompt_embedded_table(
    defn: Dict[str, Any],
    requirement: str,
    *,
    stripped_requirement: Optional[str] = None,
) -> Tuple[Dict[str, Any], str]:
    """When the requirement embeds a TSV/CSV block, that table is the only source data."""
    prompt, table = split_prompt_and_embedded_table(requirement or "")
    if not table:
        return defn, requirement or ""
    req = stripped_requirement if stripped_requirement is not None else (prompt or requirement or "")
    out = apply_uploaded_source(defn, table, requirement=req)
    meta = dict(out.get("meta") or {})
    meta["dataSource"] = "prompt"
    meta["dataTruth"] = "prompt"
    out["meta"] = meta
    return out, req


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if hasattr(value, "isoformat") and callable(getattr(value, "isoformat", None)):
        try:
            if getattr(value, "hour", 0) or getattr(value, "minute", 0) or getattr(value, "second", 0):
                return value.strftime("%Y-%m-%d %H:%M")
            return value.strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            return str(value).strip()
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        if value != value:  # NaN
            return ""
        return int(value) if value.is_integer() else value
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return ""
    numeric = text.replace(",", "")
    try:
        if "." in numeric:
            return float(numeric)
        return int(numeric)
    except ValueError:
        return text


def _field_name(header: str, used: set, index: int) -> str:
    raw = re.sub(r"[^a-z0-9]+", "_", str(header or "").lower()).strip("_")
    if not raw or raw[0].isdigit():
        raw = f"col_{raw}" if raw else f"col_{index + 1}"
    base = raw[:40]
    name = base
    n = 2
    while name in used:
        name = f"{base}_{n}"
        n += 1
    used.add(name)
    return name


def _records_from_rows(columns: List[str], raw_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    used: set = set()
    fields = [_field_name(col, used, i) for i, col in enumerate(columns)]
    out: List[Dict[str, Any]] = []
    for raw in raw_rows[:MAX_UPLOAD_ROWS]:
        if not isinstance(raw, dict):
            continue
        row = {}
        for field, header in zip(fields, columns):
            if header in raw:
                row[field] = _cell(raw.get(header))
            elif field in raw:
                row[field] = _cell(raw.get(field))
            else:
                row[field] = ""
        if any(v != "" for v in row.values()):
            out.append(row)
    return out


def parse_tabular_bytes(filename: str, raw: bytes) -> Dict[str, Any]:
    """Parse a CSV or Excel upload into columns + row dicts keyed by the header."""
    name = (filename or "upload.csv").lower()
    if name.endswith((".xlsx", ".xls")):
        import pandas as pd

        sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None, engine=None)
        frame = None
        sheet_used = ""
        for sheet_name, sheet in sheets.items():
            if sheet is not None and not sheet.empty:
                frame = sheet
                sheet_used = str(sheet_name)
                break
        if frame is None:
            raise ValueError("Excel file has no data rows.")
        columns = [str(c).strip() for c in frame.columns if str(c).strip()]
        records = frame.where(frame.notna(), "").to_dict(orient="records")
        rows = [{str(k).strip(): _cell(v) for k, v in rec.items() if str(k).strip()} for rec in records]
        out_name = filename or f"{sheet_used or 'upload'}.xlsx"
        columns = [c for c in columns if c]
        rows = [r for r in rows if any(v != "" for v in r.values())]
        if len(columns) < 1 or not rows:
            raise ValueError("The file needs a header row and at least one data row.")
        return {
            "filename": out_name,
            "columns": columns[:40],
            "rows": rows[:MAX_UPLOAD_ROWS],
            "sheetName": sheet_used,
        }
    else:
        text = raw.decode("utf-8-sig", errors="replace")
        from app_builder.services.data_import_service import _parse_csv_text

        columns, rows = _parse_csv_text(text)
        rows = [{k: _cell(v) for k, v in row.items()} for row in rows]
    columns = [c for c in columns if c]
    rows = [r for r in rows if any(v != "" for v in r.values())]
    if len(columns) < 1 or not rows:
        raise ValueError("The file needs a header row and at least one data row.")
    return {
        "filename": filename or "upload.csv",
        "columns": columns[:40],
        "rows": rows[:MAX_UPLOAD_ROWS],
    }


def apply_uploaded_source(
    defn: Dict[str, Any],
    upload: Dict[str, Any],
    *,
    requirement: str = "",
    prd: str = "",
) -> Dict[str, Any]:
    """Replace source rows, tables, and computed charts with the uploaded table."""
    columns = [str(c).strip() for c in (upload.get("columns") or []) if str(c).strip()]
    raw_rows = upload.get("rows") if isinstance(upload.get("rows"), list) else []
    if not columns or not raw_rows:
        return defn

    used: set = set()
    fields = [_field_name(col, used, i) for i, col in enumerate(columns)]
    def _display_header(header: str, field: str) -> str:
        text = str(header or field or "").strip()
        if not text or text == field or "_" in text:
            return (text or field).replace("_", " ").strip().title()
        return text

    column_defs = [
        {"field": field, "header": _display_header(header, field), "type": "string"}
        for field, header in zip(fields, columns)
    ]
    rows = _records_from_rows(columns, raw_rows)
    if not rows:
        return defn

    out = dict(defn)
    meta = dict(out.get("meta") or {})
    generated = bool(upload.get("generated"))
    # The pipeline treats these rows like an upload. The flag records that we created them.
    meta["dataSource"] = "upload"
    meta["dataTruth"] = "upload"
    meta["dataGenerated"] = generated
    meta.setdefault("appName", "Generated data app" if generated else "Uploaded data app")
    meta["uploadedFile"] = str(upload.get("filename") or ("generated-dataset.csv" if generated else "pasted-table.csv"))
    if requirement:
        meta["requirement"] = requirement
    meta["sourceDatasets"] = [
        {
            "id": "uploaded_template",
            "dataKey": SOURCE_KEY,
            "title": meta["uploadedFile"],
            "columns": column_defs,
        }
    ]
    out["meta"] = meta
    bag = dict(out.get("data") or out.get("mock") or {})
    bag[SOURCE_KEY] = rows
    out["data"] = bag
    out["mock"] = dict(bag)

    pages = []
    saw_table = False
    table_index = 0
    for page in out.get("pages") or []:
        if not isinstance(page, dict):
            pages.append(page)
            continue
        blocks = []
        for block in page.get("blocks") or []:
            if not isinstance(block, dict):
                blocks.append(block)
                continue
            if str(block.get("type") or "") == "dataTable" and str(block.get("dataKey") or "").startswith("rag_"):
                blocks.append(block)
                continue
            if str(block.get("type") or "") == "dataTable":
                table_index += 1
                # The first table reads the source sheet itself, so the screen
                # and the download are the same rows. Later tables get a copy.
                table_key = SOURCE_KEY if table_index == 1 else f"uploaded_table_{table_index}"
                block = {
                    **block,
                    "dataKey": table_key,
                    "columns": column_defs,
                    "title": block.get("title") or ("Generated dataset" if generated else "Uploaded data"),
                }
                bag[table_key] = rows
                saw_table = True
            blocks.append(block)
        pages.append({**page, "blocks": blocks})
    if pages and not saw_table:
        first = dict(pages[0])
        blocks = list(first.get("blocks") or [])
        blocks.append(
            {
                "id": "uploaded_table",
                "type": "dataTable",
                "title": "Generated dataset" if generated else "Uploaded data",
                "dataKey": SOURCE_KEY,
                "columns": column_defs,
            }
        )
        first["blocks"] = blocks
        pages[0] = first
    out["pages"] = pages

    try:
        from app_builder.services.upload_driven_app import apply_upload_driven_app

        out = apply_upload_driven_app(
            out,
            rows=rows,
            column_defs=column_defs,
            requirement=requirement,
            prd=prd,
        )
        typed_cols = (out.get("meta") or {}).get("sourceDatasets", [{}])[0].get("columns") or column_defs
        column_defs = typed_cols
    except Exception as exc:
        logger.warning("[prompt_source_upload] upload profile layout skipped: %s", exc)

    try:
        from app_builder.services.operational_metrics_compute import recompute_derived_data

        out = recompute_derived_data(out)
        from app_builder.services.predict_config import attach_predict_config

        out = attach_predict_config(out)
    except Exception as exc:
        logger.warning("[prompt_source_upload] recompute skipped: %s", exc)
        out["data"] = bag
    # The uploaded sheet stays the source of truth even if recompute adds KPI keys.
    data = dict(out.get("data") or {})
    data[SOURCE_KEY] = rows
    for page in out.get("pages") or []:
        if not isinstance(page, dict):
            continue
        for block in page.get("blocks") or []:
            if (
                isinstance(block, dict)
                and block.get("type") == "dataTable"
                and not str(block.get("dataKey") or "").startswith("rag_")
            ):
                data[str(block.get("dataKey"))] = rows
    out["data"] = data
    out["mock"] = dict(data)
    meta = dict(out.get("meta") or {})
    meta["dataSource"] = "upload"
    meta["dataTruth"] = "upload"
    meta["dataGenerated"] = bool(upload.get("generated"))
    meta["sourceDatasets"] = [
        {
            "id": "uploaded_template",
            "dataKey": SOURCE_KEY,
            "title": str(upload.get("filename") or "pasted-table.csv"),
            "columns": column_defs,
        }
    ]
    out["meta"] = meta
    return out
