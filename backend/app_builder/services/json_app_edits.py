"""Edit operations for data-driven (json_app) apps.

These apps render every screen from ``frontend/src/mock/data.json``; page .tsx files are
never used. A chat request such as "add a Quality Agent and a Defect Rate KPI" therefore has
to become edits on that document. Each operation is a small dict (see ``apply_edit``), its
values are computed from the app's own rows, and it is stored in ``meta.chatEdits`` so it can
be replayed after an upload or recompute rebuilds the screens.

Operations are idempotent: whatever an ``add_*`` creates has a stable key, so replaying
updates it in place.
"""
from __future__ import annotations

import copy
import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from app_builder.services.kpi_agents import (
    AGENT_GROUP,
    CAPABILITY,
    INTENT_COUNT,
    AgentBuild,
    _bag,
    _canonical_shell_order,
    _fmt_money,
    _humanize,
    _num,
    _source_rows,
    _specs_from_named_agents,
    _time_bucket,
    prepare_agent_context,
    slugify,
)

logger = logging.getLogger("app_builder")

AGGREGATES = ("count", "count_distinct", "sum", "avg", "min", "max", "percent_of_rows")
FILTER_OPS = ("eq", "ne", "gt", "gte", "lt", "lte", "contains", "in", "not_empty")
FORMATS = ("number", "percent", "inr", "usd", "days", "hours")
CHART_TYPES = {"bar": "barChart", "line": "lineChart", "pie": "pieChart"}
THEME_COLORS = (
    "primary", "primaryDark", "primaryLight", "secondary", "background",
    "surface", "text", "muted", "danger", "success", "warning", "info", "border",
)
_KPI_COLORS = ("primary", "success", "warning", "error", "info")
_BUILT_IN_PAGES = ("predict", "observability")
_MAX_POINTS = 24


class EditError(ValueError):
    """The operation cannot be applied; the message is shown to the user."""


# --------------------------------------------------------------------------- lookups
def _norm(text: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def _required(op: Dict[str, Any], key: str) -> str:
    value = str(op.get(key) or "").strip()
    if not value:
        raise EditError(f"'{key}' is missing for {op.get('op')}.")
    return value


def find_page(defn: Dict[str, Any], ref: Any) -> Dict[str, Any]:
    pages = [p for p in defn.get("pages") or [] if isinstance(p, dict)]
    want = _norm(ref) or "dashboard"
    for page in pages:
        if want in (_norm(page.get("id")), _norm(page.get("title"))):
            return page
    for page in pages:
        if want in (f"{_norm(page.get('title'))} page", f"{_norm(page.get('title'))} agent"):
            return page
    if want == "dashboard" and pages:
        return pages[0]
    raise EditError(f"There is no page called '{ref}'.")


def _content_page(defn: Dict[str, Any], ref: Any) -> Dict[str, Any]:
    """A page whose blocks are rendered. Predict and Observability have fixed screens."""
    page = find_page(defn, ref)
    if str(page.get("id") or "").lower() in _BUILT_IN_PAGES:
        raise EditError(f"The {page.get('title')} page has a fixed layout, so widgets cannot be added to it.")
    return page


def _column(rows: List[Dict[str, Any]], name: Any) -> str:
    want = _norm(name)
    for field in rows[0].keys() if rows else ():
        if _norm(field) == want:
            return str(field)
    raise EditError(f"The app data has no column '{name}'.")


# --------------------------------------------------------------------------- compute
def _matches(row: Dict[str, Any], rule: Dict[str, Any]) -> bool:
    left = row.get(rule["field"])
    op = rule["op"]
    if op == "not_empty":
        return left not in (None, "")
    right = row.get(rule["value_field"]) if rule.get("value_field") else rule.get("value")
    if op == "in":
        options = right if isinstance(right, list) else [right]
        return str(left).strip().lower() in {str(o).strip().lower() for o in options}
    if op == "contains":
        return str(right or "").strip().lower() in str(left or "").lower()
    a, b = _num(left), _num(right)
    if op in ("eq", "ne"):
        same = a == b if a is not None and b is not None else str(left).strip().lower() == str(right).strip().lower()
        return same if op == "eq" else not same
    if a is None or b is None:
        # ISO dates and months compare correctly as text.
        if left in (None, "") or right in (None, ""):
            return False
        a, b = str(left), str(right)
    return {"gt": a > b, "gte": a >= b, "lt": a < b, "lte": a <= b}[op]


def _rules(op: Dict[str, Any], rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for raw in op.get("filters") or []:
        if not isinstance(raw, dict):
            raise EditError("Each filter must be an object with field, op and value.")
        kind = str(raw.get("op") or "eq").lower()
        if kind not in FILTER_OPS:
            raise EditError(f"Unknown filter '{kind}'.")
        rule = {"field": _column(rows, raw.get("field")), "op": kind, "value": raw.get("value")}
        if raw.get("value_field"):
            rule["value_field"] = _column(rows, raw["value_field"])
        elif kind != "not_empty":
            if raw.get("value") in (None, "", []):
                raise EditError(f"The filter on '{rule['field']}' has no value.")
            # A column name given as the value means "compare the two columns".
            twin = next((str(f) for f in rows[0] if isinstance(raw["value"], str) and _norm(f) == _norm(raw["value"])), "") if rows else ""
            if twin and twin != rule["field"]:
                rule["value_field"] = twin
            elif kind in ("gt", "gte", "lt", "lte") and _num(raw["value"]) is None and any(
                isinstance(r.get(rule["field"]), (int, float)) or _num(r.get(rule["field"])) is not None for r in rows
            ):
                raise EditError(f"'{raw['value']}' is not a number to compare '{rule['field']}' with.")
        out.append(rule)
    return out


def _mask(op: Dict[str, Any], rows: List[Dict[str, Any]]) -> List[bool]:
    rules = _rules(op, rows)
    return [all(_matches(row, rule) for rule in rules) for row in rows]


def _measure(op: Dict[str, Any], rows: List[Dict[str, Any]]) -> Tuple[str, str, str]:
    """(aggregate, column, multiplier column) after checking them against the data."""
    agg = str(op.get("aggregate") or "count").lower()
    if agg not in AGGREGATES:
        raise EditError(f"Unknown calculation '{agg}'.")
    if agg in ("count", "percent_of_rows"):
        return agg, "", ""
    field = _column(rows, _required(op, "field"))
    factor = _column(rows, op["multiply_by"]) if op.get("multiply_by") else ""
    if agg != "count_distinct":
        for col in filter(None, (field, factor)):
            if not any(_num(r.get(col)) is not None for r in rows):
                raise EditError(f"Column '{col}' has no numbers to calculate {agg} from.")
    return agg, field, factor


def _aggregate(
    rows: List[Dict[str, Any]], measure: Tuple[str, str, str], total: Optional[int] = None
) -> Optional[float]:
    agg, field, factor = measure
    if agg == "count":
        return float(len(rows))
    if agg == "percent_of_rows":
        return 100.0 * len(rows) / total if total else None
    if agg == "count_distinct":
        return float(len({str(r.get(field)).strip() for r in rows if r.get(field) not in (None, "")}))
    values = []
    for row in rows:
        value = _num(row.get(field))
        if value is not None and factor:
            other = _num(row.get(factor))
            value = None if other is None else value * other
        if value is not None:
            values.append(value)
    if not values:
        return 0.0 if agg == "sum" else None
    return {"sum": sum(values), "avg": sum(values) / len(values), "min": min(values), "max": max(values)}[agg]


def _format(value: Optional[float], fmt: str) -> str:
    if value is None:
        return "—"
    if fmt == "percent":
        return f"{value:.1f}%"
    if fmt in ("inr", "usd"):
        return _fmt_money(value, "₹" if fmt == "inr" else "$")
    text = f"{value:,.0f}" if float(value).is_integer() else f"{value:,.1f}"
    return text + {"days": " days", "hours": " h"}.get(fmt, "")


_OP_WORDS = {"eq": "is", "ne": "is not", "gt": ">", "gte": "≥", "lt": "<", "lte": "≤", "contains": "contains", "in": "is one of"}


def _explain(op: Dict[str, Any], rows: List[Dict[str, Any]], measure: Optional[Tuple[str, str, str]] = None) -> str:
    """Plain wording of the calculation, so the user can check it matches the name."""
    text = ""
    if measure:
        agg, field, factor = measure
        what = _humanize(field) + (f" × {_humanize(factor)}" if factor else "") if field else ""
        text = {
            "count": "number of records", "percent_of_rows": "share of all records",
            "count_distinct": f"number of different {what} values", "sum": f"total {what}",
            "avg": f"average {what}", "min": f"lowest {what}", "max": f"highest {what}",
        }[agg]
    parts = []
    for rule in _rules(op, rows):
        if rule["op"] == "not_empty":
            parts.append(f"{_humanize(rule['field'])} is filled in")
            continue
        right = _humanize(rule["value_field"]) if rule.get("value_field") else rule.get("value")
        right = ", ".join(map(str, right)) if isinstance(right, list) else right
        parts.append(f"{_humanize(rule['field'])} {_OP_WORDS[rule['op']]} {right}")
    return " where ".join(filter(None, (text, " and ".join(parts))))


def _need_rows(defn: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = _source_rows(defn)
    if not rows:
        raise EditError("This app has no data rows to calculate from. Upload a data file first.")
    return rows


# --------------------------------------------------------------------------- KPIs
def _kpi_items(page: Dict[str, Any]):
    for block in page.get("blocks") or []:
        if isinstance(block, dict) and block.get("type") == "kpiRow":
            for item in block.get("items") or []:
                if isinstance(item, dict):
                    yield block, item


def _find_kpi(page: Dict[str, Any], label: str):
    for block, item in _kpi_items(page):
        if _norm(item.get("label")) == _norm(label):
            return block, item
    raise EditError(f"There is no KPI called '{label}' on {page.get('title')}.")


def _add_kpi(defn: Dict[str, Any], op: Dict[str, Any]) -> str:
    label = _required(op, "label")
    page = _content_page(defn, op.get("page"))
    rows = _need_rows(defn)
    measure = _measure(op, rows)
    picked = [r for r, ok in zip(rows, _mask(op, rows)) if ok]
    fmt = str(op.get("format") or "").lower()
    if fmt not in FORMATS:
        fmt = "percent" if measure[0] == "percent_of_rows" else "number"
    value = _format(_aggregate(picked, measure, total=len(rows)), fmt)

    key = f"chat_kpi_{slugify(label)}"
    block = item = None
    for b, i in _kpi_items(page):
        if i.get("valueKey") == key:
            block, item = b, i
            break
    if item is None:
        for b, i in _kpi_items(page):
            if _norm(i.get("label")) == _norm(label):
                block, item = b, i
                break
    updated = item is not None
    if item is None:
        block = next((b for b in page.get("blocks") or [] if isinstance(b, dict) and b.get("type") == "kpiRow"), None)
        if block is None:
            block = {"type": "kpiRow", "dataKey": f"kpis_{page['id']}", "items": []}
            page["blocks"] = [block, *(page.get("blocks") or [])]
        items = block.setdefault("items", [])
        item = {"color": _KPI_COLORS[len(items) % len(_KPI_COLORS)]}
        items.append(item)
    item.update(label=label, valueKey=key)
    data_key = str(block.get("dataKey") or f"kpis_{page['id']}")
    block["dataKey"] = data_key
    bundle = defn["data"].get(data_key)
    defn["data"][data_key] = {**(bundle if isinstance(bundle, dict) else {}), key: value}
    return f"{'Updated' if updated else 'Added'} KPI \"{label}\" on {page.get('title')}: {value} ({_explain(op, rows, measure)})"


def _remove_kpi(defn: Dict[str, Any], op: Dict[str, Any]) -> str:
    page = find_page(defn, op.get("page"))
    block, item = _find_kpi(page, _required(op, "label"))
    block["items"] = [i for i in block["items"] if i is not item]
    if not block["items"]:
        page["blocks"] = [b for b in page["blocks"] if b is not block]
    return f"Removed KPI \"{item.get('label')}\" from {page.get('title')}"


# --------------------------------------------------------------------------- blocks
def _put_block(page: Dict[str, Any], block: Dict[str, Any]) -> None:
    """Replace the block with the same id, or add it: charts go above the first table."""
    blocks = list(page.get("blocks") or [])
    for i, existing in enumerate(blocks):
        if isinstance(existing, dict) and existing.get("id") == block["id"]:
            blocks[i] = block
            page["blocks"] = blocks
            return
    at = len(blocks)
    if block["type"] in CHART_TYPES.values():
        at = next((i for i, b in enumerate(blocks) if isinstance(b, dict) and b.get("type") == "dataTable"), at)
    blocks.insert(at, block)
    page["blocks"] = blocks


def _add_chart(defn: Dict[str, Any], op: Dict[str, Any]) -> str:
    title = _required(op, "title")
    page = _content_page(defn, op.get("page"))
    kind = str(op.get("chart_type") or "bar").lower()
    if kind not in CHART_TYPES:
        raise EditError(f"Chart type '{kind}' is not available. Use bar, line or pie.")
    rows = _need_rows(defn)
    dimension = _column(rows, _required(op, "group_by"))
    measure = _measure(op, rows)
    if measure[0] == "percent_of_rows" and not op.get("filters"):
        raise EditError("A percentage chart needs a filter that says which records count.")

    groups: Dict[str, List[Dict[str, Any]]] = {}
    totals: Dict[str, int] = {}
    labels: Dict[str, str] = {}
    for row, ok in zip(rows, _mask(op, rows)):
        raw = row.get(dimension)
        if raw in (None, ""):
            continue
        sort_key, label = _time_bucket(raw) if kind == "line" else (str(raw).strip(), str(raw).strip())
        labels[sort_key] = label
        totals[sort_key] = totals.get(sort_key, 0) + 1
        if ok:
            groups.setdefault(sort_key, []).append(row)
    points = []
    for sort_key in sorted(labels):
        value = _aggregate(groups.get(sort_key, []), measure, total=totals[sort_key])
        if value is not None:
            points.append({"name": labels[sort_key], "value": round(value, 2)})
    if kind == "line":
        points = points[-_MAX_POINTS:]
    else:
        points = sorted(points, key=lambda p: -p["value"])[:12]
    if len([p for p in points if p["value"]]) < (2 if kind == "pie" else 1) or len(points) < 2:
        raise EditError(f"There is not enough data by {_humanize(dimension)} to draw \"{title}\".")

    key = f"chat_chart_{slugify(page['id'])}_{slugify(title)}"
    block: Dict[str, Any] = {"id": key, "type": CHART_TYPES[kind], "title": title, "dataKey": key}
    if kind != "pie":
        series = str(op.get("series_name") or "").strip() or (_humanize(measure[1]) if measure[1] else "Records")
        block.update(xAxisKey="name", series=[{"dataKey": "value", "name": series}])
    defn["data"][key] = points
    _put_block(page, block)
    return f"Added {kind} chart \"{title}\" to {page.get('title')}"


def _add_table(defn: Dict[str, Any], op: Dict[str, Any]) -> str:
    title = _required(op, "title")
    page = _content_page(defn, op.get("page"))
    rows = _need_rows(defn)
    columns = [_column(rows, c) for c in op.get("columns") or []] or list(rows[0].keys())[:8]
    picked = [{c: r.get(c, "") for c in columns} for r, ok in zip(rows, _mask(op, rows)) if ok]
    key = f"chat_table_{slugify(page['id'])}_{slugify(title)}"
    defn["data"][key] = picked
    _put_block(page, {
        "id": key, "type": "dataTable", "title": title, "dataKey": key, "searchable": True,
        "columns": [{"field": c, "header": _humanize(c)} for c in columns],
        "emptyMessage": "No matching records",
    })
    return f"Added table \"{title}\" to {page.get('title')} ({len(picked)} records)"


def _add_text(defn: Dict[str, Any], op: Dict[str, Any]) -> str:
    text = _required(op, "text")
    page = _content_page(defn, op.get("page"))
    _put_block(page, {"id": f"chat_text_{slugify(text)}", "type": "text", "content": text})
    return f"Added text to {page.get('title')}"


def _find_block(page: Dict[str, Any], title: str) -> Dict[str, Any]:
    for block in page.get("blocks") or []:
        if isinstance(block, dict) and block.get("title") and _norm(block["title"]) == _norm(title):
            return block
    raise EditError(f"There is no chart or table called '{title}' on {page.get('title')}.")


def _remove_block(defn: Dict[str, Any], op: Dict[str, Any]) -> str:
    page = find_page(defn, op.get("page"))
    block = _find_block(page, _required(op, "title"))
    page["blocks"] = [b for b in page["blocks"] if b is not block]
    return f"Removed \"{block.get('title')}\" from {page.get('title')}"


# --------------------------------------------------------------------------- pages
def _add_page(defn: Dict[str, Any], op: Dict[str, Any]) -> str:
    title = _required(op, "title")
    page_id = f"page_{slugify(title)}"
    for page in defn["pages"]:
        if page.get("id") == page_id:
            return f"Page \"{page.get('title')}\" is in place"
        if _norm(page.get("title")) == _norm(title):
            raise EditError(f"A page called '{title}' already exists.")
    defn["pages"].append({"id": page_id, "title": title, "subtitle": str(op.get("subtitle") or ""), "blocks": []})
    defn["navigation"].append({
        "label": title, "path": f"/{slugify(title).replace('_', '-')}", "icon": "Dashboard",
        "pageId": page_id, "group": "", "badge": "",
    })
    return f"Added page \"{title}\""


def _drop_page(defn: Dict[str, Any], page_id: str) -> None:
    defn["pages"] = [p for p in defn["pages"] if p.get("id") != page_id]
    defn["navigation"] = [n for n in defn["navigation"] if n.get("pageId") != page_id]


def _remove_page(defn: Dict[str, Any], op: Dict[str, Any]) -> str:
    page = find_page(defn, _required(op, "page"))
    if page.get("kind") == "agent" or str(page.get("id")).startswith("agent_"):
        return _remove_agent(defn, {"op": "remove_agent", "name": page.get("title")})
    if len(defn["pages"]) <= 1 or page is defn["pages"][0]:
        raise EditError(f"{page.get('title')} is the home page and cannot be removed.")
    _drop_page(defn, page["id"])
    return f"Removed page \"{page.get('title')}\""


def _rename(defn: Dict[str, Any], op: Dict[str, Any]) -> str:
    target = str(op.get("target") or "").lower()
    new = _required(op, "to")
    if target == "app":
        defn["meta"]["appName"] = new
        return f"Renamed the app to \"{new}\""
    old = _required(op, "from")
    if target == "kpi":
        _, item = _find_kpi(find_page(defn, op.get("page")), old)
        item["label"] = new
    elif target == "block":
        _find_block(find_page(defn, op.get("page")), old)["title"] = new
    elif target in ("page", "agent"):
        page = find_page(defn, old)
        page["title"] = new
        for nav in defn["navigation"]:
            if nav.get("pageId") == page["id"]:
                nav["label"] = new
        for agent in defn["meta"].get("agents") or []:
            if agent.get("pageId") == page["id"]:
                agent["name"] = new
    else:
        raise EditError(f"Cannot rename '{target}'.")
    return f"Renamed \"{old}\" to \"{new}\""


# --------------------------------------------------------------------------- agents
def _clear_agent_data(defn: Dict[str, Any], agent_id: str, page_id: str) -> None:
    keys = {f"kpis_{page_id}"}
    for page in defn["pages"]:
        if page.get("id") == page_id:
            keys |= {str(b.get("dataKey")) for b in page.get("blocks") or [] if isinstance(b, dict) and b.get("dataKey")}
    for key in keys:
        if key.startswith((f"agent_{agent_id}_", "kpis_agent_")):
            defn["data"].pop(key, None)


def _show_filter_columns(build: AgentBuild, op: Dict[str, Any], rows: List[Dict[str, Any]]) -> None:
    """The findings table has to show the values that caused each record to be flagged."""
    table = next((b for b in build.blocks if b.get("type") == "dataTable"), None)
    if not table:
        return
    wanted = [f for rule in _rules(op, rows) for f in (rule["field"], rule.get("value_field")) if f]
    have = [c["field"] for c in table["columns"]]
    fields = list(dict.fromkeys([*have[:2], *wanted, *have[2:]]))
    table["columns"] = [{"field": f, "header": _humanize(f)} for f in fields]
    picked = [r for r, ok in zip(rows, build.mask) if ok]
    build.data[table["dataKey"]] = [{f: r.get(f, "") for f in fields} for r in picked]


def _add_agent(defn: Dict[str, Any], op: Dict[str, Any]) -> str:
    name = _required(op, "name")
    purpose = _required(op, "purpose")
    spec = _specs_from_named_agents([{"name": name, "purpose": purpose}])[0]
    agents = [a for a in defn["meta"].get("agents") or [] if isinstance(a, dict)]
    current = next((a for a in agents if a.get("pageId") == spec["pageId"]), None)
    others = [a for a in agents if a is not current]
    order = int(current["order"]) if current else max([int(a.get("order") or 0) for a in others], default=0) + 1
    spec.update(order=order, total=len(others) + 1, badge=f"Agent {order}")
    if op.get("focus_label"):
        spec["kpi"]["label"] = str(op["focus_label"]).strip()

    rows, roles = prepare_agent_context(defn)
    filtered = bool(op.get("filters"))
    mask = _mask(op, rows) if filtered and rows else []
    # Two agents must not show the same screen, and explicit filters decide the findings.
    if filtered or spec["findingKind"] in {a.get("findingKind") for a in others}:
        spec["findingKind"] = "generic"
    build = AgentBuild(spec, defn, rows, roles)
    build.bind()
    if mask:
        build.mask, build.intent, build.mode = mask, INTENT_COUNT, "sum"
    build.build_cards()
    build.build_charts()
    if mask:
        _show_filter_columns(build, op, rows)
    page, nav, extra = build.assemble()

    if current:
        _clear_agent_data(defn, spec["id"], spec["pageId"])
        _drop_page(defn, spec["pageId"])
    pages, navigation = _canonical_shell_order([*defn["pages"], page], [*defn["navigation"], nav])
    defn["pages"], defn["navigation"] = pages, navigation
    defn["data"].update(extra["data"])
    defn["meta"]["agents"] = sorted([*others, extra["meta"]], key=lambda a: int(a.get("order") or 0))
    caps = list(defn["meta"].get("capabilities") or [])
    if CAPABILITY not in caps:
        defn["meta"]["capabilities"] = [*caps, CAPABILITY]
    found = f": flags {sum(mask)} of {len(rows)} records, where {_explain(op, rows)}" if mask else ""
    return f"{'Updated' if current else 'Added'} {spec['name']} under {AGENT_GROUP}{found}"


def _remove_agent(defn: Dict[str, Any], op: Dict[str, Any]) -> str:
    want = re.sub(r"\s+agent$", "", _norm(_required(op, "name")))
    agents = [a for a in defn["meta"].get("agents") or [] if isinstance(a, dict)]
    agent = next((a for a in agents if re.sub(r"\s+agent$", "", _norm(a.get("name"))) == want), None)
    if not agent:
        raise EditError(f"There is no agent called '{op['name']}'.")
    _clear_agent_data(defn, str(agent.get("id")), str(agent.get("pageId")))
    _drop_page(defn, str(agent.get("pageId")))
    defn["meta"]["agents"] = [a for a in agents if a is not agent]
    return f"Removed {agent.get('name')}"


# --------------------------------------------------------------------------- theme
def _set_theme(defn: Dict[str, Any], op: Dict[str, Any]) -> str:
    changes: Dict[str, Any] = {}
    colors = op.get("colors") if isinstance(op.get("colors"), dict) else {}
    for name, value in colors.items():
        if name in THEME_COLORS and re.fullmatch(r"#[0-9a-fA-F]{6}", str(value)):
            changes[name] = str(value)
    palette = [c for c in op.get("chart_palette") or [] if re.fullmatch(r"#[0-9a-fA-F]{6}", str(c))]
    if palette:
        changes["chartPalette"] = palette
    font = str(op.get("font") or "").strip()
    if re.fullmatch(r"[A-Za-z0-9 \-]{2,40}", font):
        changes["fontFamily"] = font
    if op.get("sidebar") in ("light", "brand"):
        changes["shellVariant"] = op["sidebar"]
    if not changes:
        raise EditError("No usable colors or font were given for the theme.")
    defn["theme"] = {**(defn.get("theme") or {}), **changes}
    return "Updated the theme (" + ", ".join(sorted(changes)) + ")"


_HANDLERS: Dict[str, Callable[[Dict[str, Any], Dict[str, Any]], str]] = {
    "add_agent": _add_agent,
    "remove_agent": _remove_agent,
    "add_kpi": _add_kpi,
    "remove_kpi": _remove_kpi,
    "add_chart": _add_chart,
    "add_table": _add_table,
    "add_text": _add_text,
    "remove_block": _remove_block,
    "add_page": _add_page,
    "remove_page": _remove_page,
    "rename": _rename,
    "set_theme": _set_theme,
}


# --------------------------------------------------------------------------- public API
def _working_copy(defn: Dict[str, Any]) -> Dict[str, Any]:
    """Copy everything an edit may touch. Dataset rows are shared because edits never mutate them."""
    out = dict(defn)
    out["data"] = dict(_bag(defn))
    out["meta"] = copy.deepcopy(defn.get("meta") or {})
    out["pages"] = copy.deepcopy([p for p in defn.get("pages") or [] if isinstance(p, dict)])
    out["navigation"] = copy.deepcopy([n for n in defn.get("navigation") or [] if isinstance(n, dict)])
    return out


def _finish(out: Dict[str, Any], had_mock: bool) -> Dict[str, Any]:
    if had_mock:
        out["mock"] = dict(out["data"])
    return out


def apply_edit(defn: Dict[str, Any], op: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    """Apply one operation. Returns (new definition, what changed) or raises ``EditError``."""
    handler = _HANDLERS.get(str((op or {}).get("op") or ""))
    if not handler:
        raise EditError(f"Unknown change '{(op or {}).get('op')}'.")
    out = _working_copy(defn)
    message = handler(out, op)
    return _finish(out, "mock" in defn), message


def apply_edits(
    defn: Dict[str, Any], ops: List[Dict[str, Any]]
) -> Tuple[Dict[str, Any], List[str], List[Tuple[Dict[str, Any], str]]]:
    """Apply operations in order and remember the ones that worked.

    Returns (definition, messages, [(failed op, reason)]).
    """
    out = defn
    applied: List[Dict[str, Any]] = []
    messages: List[str] = []
    failed: List[Tuple[Dict[str, Any], str]] = []
    for op in ops:
        try:
            out, message = apply_edit(out, op)
            applied.append(op)
            messages.append(message)
        except EditError as exc:
            failed.append((op, str(exc)))
        except Exception as exc:
            logger.warning("[json_app_edits] %s failed", op, exc_info=True)
            failed.append((op, f"Could not apply {op.get('op') if isinstance(op, dict) else op}: {exc}"))
    if applied:
        meta = dict(out.get("meta") or {})
        meta["chatEdits"] = [*(meta.get("chatEdits") or []), *applied]
        out = {**out, "meta": meta}
    return out, messages, failed


def replay_edits(defn: Dict[str, Any]) -> Dict[str, Any]:
    """Re-apply saved chat edits after screens or data were rebuilt. Never raises."""
    meta = defn.get("meta") if isinstance(defn, dict) and isinstance(defn.get("meta"), dict) else {}
    out = defn
    for op in meta.get("chatEdits") or []:
        try:
            out, _ = apply_edit(out, op)
        except EditError as exc:
            # Expected for removals and renames that are already in effect.
            logger.debug("[json_app_edits] replay skipped %s: %s", op, exc)
        except Exception:
            logger.warning("[json_app_edits] replay failed for %s", op, exc_info=True)
    return out
