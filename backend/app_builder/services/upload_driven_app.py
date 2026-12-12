"""Scaffold and bind dashboard pages from an uploaded DataProfile."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from app_builder.services.data_profile import apply_column_types, profile_columns
from app_builder.services.prompt_source_upload import SOURCE_KEY
from app_builder.services.ticket_analytics import (
    is_support_ticket_profile,
    support_chart_blocks,
    support_kpi_items,
)


def _wants_predict(requirement: str) -> bool:
    return bool(re.search(r"\b(predict|forecast|what.?if)\b", (requirement or ""), re.I))


def _count_visual_blocks(pages: List[Dict[str, Any]]) -> int:
    n = 0
    for page in pages:
        if not isinstance(page, dict):
            continue
        for block in page.get("blocks") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") in ("kpiRow", "lineChart", "barChart", "pieChart", "dataTable"):
                n += 1
    return n


def _kpi_items_for_profile(profile: Dict[str, Any]) -> List[Dict[str, Any]]:
    if is_support_ticket_profile(profile):
        return support_kpi_items()
    items: List[Dict[str, Any]] = []
    domain = str(profile.get("domain") or "")
    measures = list(profile.get("measures") or [])
    currency = next(
        (c for c in profile.get("columns") or [] if isinstance(c, dict) and c.get("role") == "currency"),
        None,
    )
    rate_cols = [
        c for c in profile.get("columns") or []
        if isinstance(c, dict) and c.get("role") == "rate"
    ]

    items.append({"label": "Records", "valueKey": "total_records", "color": "primary"})
    if currency:
        items.append(
            {
                "label": f"Total {currency.get('header') or 'spend'}",
                "valueKey": "total_primary_spend",
                "color": "success",
            }
        )
    elif measures:
        m0 = measures[0]
        hdr = next(
            (str(c.get("header") or m0) for c in profile.get("columns") or [] if c.get("field") == m0),
            m0.replace("_", " ").title(),
        )
        items.append({"label": f"Total {hdr}", "valueKey": "total_primary_measure", "color": "success"})

    for rc in rate_cols[:2]:
        field = str(rc.get("field") or "")
        items.append(
            {
                "label": f"Avg {rc.get('header') or field}",
                "valueKey": f"avg_{field}",
                "color": "info",
            }
        )

    cats = list(profile.get("categories") or [])
    if domain == "vendor" or any("risk" in str(c).lower() for c in cats):
        items.append({"label": "High risk count", "valueKey": "high_risk_count", "color": "error"})
    elif cats:
        cat_field = cats[0]
        items.append(
            {
                "label": f"{cat_field.replace('_', ' ').title()} groups",
                "valueKey": "category_group_count",
                "color": "warning",
            }
        )

    return items[:6]


def _chart_blocks_for_profile(profile: Dict[str, Any], page_id: str) -> List[Dict[str, Any]]:
    if is_support_ticket_profile(profile):
        dash, analytics = support_chart_blocks(profile)
        return dash if page_id == "dashboard" else analytics
    label = str(profile.get("primaryLabel") or "")
    category = str(profile.get("primaryCategory") or "")
    measure = str(profile.get("primaryMeasure") or "")
    blocks: List[Dict[str, Any]] = []
    if not measure:
        return blocks

    domain = str(profile.get("domain") or "")
    if domain == "vendor" and label:
        dim = label
    else:
        dim = category or label
    if dim:
        bar_key = f"chart_{page_id}_by_{dim}"
        blocks.append(
            {
                "type": "barChart",
                "title": f"{measure.replace('_', ' ').title()} by {dim.replace('_', ' ')}",
                "dataKey": bar_key,
                "xAxisKey": dim,
                "series": [{"dataKey": measure, "name": measure.replace("_", " ").title()}],
            }
        )
        if category and category != dim:
            pie_key = f"chart_{page_id}_pie_{category}"
            blocks.append(
                {
                    "type": "pieChart",
                    "title": f"Distribution by {category.replace('_', ' ')}",
                    "dataKey": pie_key,
                    "categoryKey": category,
                    "valueKey": measure,
                }
            )
        elif category:
            pie_key = f"chart_{page_id}_pie_{category}"
            blocks.append(
                {
                    "type": "pieChart",
                    "title": f"Count by {category.replace('_', ' ')}",
                    "dataKey": pie_key,
                    "categoryKey": category,
                    "valueKey": "_count",
                }
            )
    return blocks


def _default_navigation(include_predict: bool) -> List[Dict[str, Any]]:
    nav = [
        {"label": "Dashboard", "path": "/", "icon": "Dashboard", "pageId": "dashboard"},
        {"label": "Data", "path": "/data", "icon": "TableChart", "pageId": "data"},
        {"label": "Analytics", "path": "/analytics", "icon": "Insights", "pageId": "analytics"},
    ]
    if include_predict:
        nav.append({"label": "Predict", "path": "/predict", "icon": "TrendingUp", "pageId": "predict"})
    return nav


def _scaffold_pages(
    profile: Dict[str, Any],
    column_defs: List[Dict[str, Any]],
    requirement: str,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    include_predict = (
        _wants_predict(requirement)
        or len(profile.get("measures") or []) >= 2
        or is_support_ticket_profile(profile)
    )
    nav = _default_navigation(include_predict)
    kpi_items = _kpi_items_for_profile(profile)
    if is_support_ticket_profile(profile):
        dash_charts, analytics_charts = support_chart_blocks(profile)
    else:
        dash_charts = _chart_blocks_for_profile(profile, "dashboard")[:2]
        analytics_charts = _chart_blocks_for_profile(profile, "analytics")

    pages: List[Dict[str, Any]] = [
        {
            "id": "dashboard",
            "title": "Dashboard",
            "subtitle": "KPIs and breakdowns from your upload",
            "blocks": [
                {"type": "kpiRow", "dataKey": "kpis_dashboard", "items": kpi_items},
                *dash_charts,
            ],
        },
        {
            "id": "data",
            "title": "Data",
            "subtitle": "Uploaded rows",
            "blocks": [
                {
                    "type": "dataTable",
                    "title": "Source data",
                    "dataKey": SOURCE_KEY,
                    "columns": column_defs,
                    "searchable": True,
                }
            ],
        },
        {
            "id": "analytics",
            "title": "Analytics",
            "subtitle": "Aggregates from source",
            "blocks": analytics_charts
            or [
                {
                    "type": "barChart",
                    "title": "Top values",
                    "dataKey": "chart_analytics_top",
                    "xAxisKey": profile.get("primaryLabel") or "name",
                    "series": [
                        {
                            "dataKey": profile.get("primaryMeasure") or "value",
                            "name": "Value",
                        }
                    ],
                }
            ],
        },
    ]
    if include_predict:
        pages.append(
            {
                "id": "predict",
                "title": "Predict",
                "subtitle": "What-if scenarios on numeric columns",
                "blocks": [{"type": "text", "content": "", "hidden": True}],
            }
        )
    return pages, nav


def _icon_for_page(page_id: str, title: str) -> str:
    blob = f"{page_id} {title}".lower()
    if "analytic" in blob:
        return "Insights"
    if "report" in blob:
        return "Assessment"
    if page_id == "data" or blob.strip() == "data":
        return "TableChart"
    if "predict" in blob:
        return "TrendingUp"
    if "observ" in blob:
        return "Visibility"
    return "Dashboard" if "dash" in blob or page_id == "dashboard" else "Article"


def align_pages_to_prompt_screens(
    defn: Dict[str, Any],
    requirement: str = "",
) -> Dict[str, Any]:
    """Sidebar pages follow the screens named in the user prompt."""
    from app_builder.services.app_definition_generator import extract_screens_from_plan

    screens = extract_screens_from_plan(requirement=requirement or "")
    if len(screens) < 2:
        return defn

    pages_in = [p for p in (defn.get("pages") or []) if isinstance(p, dict)]
    by_id = {str(p.get("id") or ""): p for p in pages_in}
    by_title = {str(p.get("title") or "").strip().lower(): p for p in pages_in}

    aligned: List[Dict[str, Any]] = []
    used: set = set()
    for i, screen in enumerate(screens):
        sid = str(screen.get("id") or "")
        title = str(screen.get("title") or sid)
        existing = by_id.get(sid) or by_title.get(title.lower())
        if existing:
            page = {**existing, "id": sid or existing.get("id"), "title": title}
        else:
            page = {
                "id": sid,
                "title": title,
                "subtitle": title,
                "blocks": [],
            }
        aligned.append(page)
        used.add(str(page.get("id") or ""))

    for extra_id in ("predict", "observability"):
        extra = by_id.get(extra_id)
        if extra and extra_id not in used:
            aligned.append(extra)
            used.add(extra_id)

    nav = []
    for i, page in enumerate(aligned):
        pid = str(page.get("id") or f"page_{i}")
        title = str(page.get("title") or pid)
        nav.append(
            {
                "label": title,
                "path": "/" if i == 0 else f"/{pid.replace('_', '-')}",
                "icon": _icon_for_page(pid, title),
                "pageId": pid,
            }
        )

    out = dict(defn)
    out["pages"] = aligned
    out["navigation"] = nav
    return out


def _has_page(pages: List[Dict[str, Any]], page_id: str, *title_needles: str) -> bool:
    needle = page_id.lower()
    extras = tuple(t.lower() for t in title_needles)
    for page in pages:
        if not isinstance(page, dict):
            continue
        pid = str(page.get("id") or "").lower()
        title = str(page.get("title") or "").lower()
        if pid == needle or needle in title:
            return True
        if any(extra and extra in title for extra in extras):
            return True
    return False


def _rebuild_upload_navigation(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Prefer Dashboard → Data → Analytics → Predict, then any other pages."""
    by_id = {str(p.get("id") or ""): p for p in pages if isinstance(p, dict)}
    preferred = []
    for pid in ("dashboard", "data", "analytics", "predict", "observability"):
        if pid in by_id:
            preferred.append(pid)
    # Treat first non-standard page as home/dashboard when "dashboard" id is absent.
    if "dashboard" not in preferred and pages:
        first_id = str(pages[0].get("id") or "") if isinstance(pages[0], dict) else ""
        if first_id and first_id not in preferred:
            preferred.insert(0, first_id)
    rest = [
        str(p.get("id") or "")
        for p in pages
        if isinstance(p, dict) and str(p.get("id") or "") not in preferred
    ]
    ordered_ids = [pid for pid in preferred + rest if pid]
    nav: List[Dict[str, Any]] = []
    for i, pid in enumerate(ordered_ids):
        page = by_id.get(pid) or {}
        title = str(page.get("title") or pid.replace("_", " ").title())
        label = {
            "dashboard": "Dashboard",
            "data": "Data",
            "analytics": "Analytics",
            "predict": "Predict",
            "observability": "Observability",
        }.get(pid, title)
        path = "/" if i == 0 else f"/{pid.replace('_', '-')}"
        nav.append(
            {
                "label": label,
                "path": path,
                "icon": _icon_for_page(pid, title),
                "pageId": pid,
            }
        )
    return nav


def _ensure_nav_and_secondary_pages(
    defn: Dict[str, Any],
    profile: Dict[str, Any],
    column_defs: List[Dict[str, Any]],
    requirement: str,
) -> Dict[str, Any]:
    """Guarantee Data / Analytics / Predict exist for every upload-driven app."""
    out = align_pages_to_prompt_screens(defn, requirement)
    pages = [p for p in (out.get("pages") or []) if isinstance(p, dict)]
    if not pages:
        return out

    include_predict = (
        _wants_predict(requirement)
        or len(profile.get("measures") or []) >= 2
        or is_support_ticket_profile(profile)
    )
    if is_support_ticket_profile(profile):
        dash_charts, analytics_charts = support_chart_blocks(profile)
    else:
        dash_charts = _chart_blocks_for_profile(profile, "dashboard")[:2]
        analytics_charts = _chart_blocks_for_profile(profile, "analytics")

    table_block = {
        "type": "dataTable",
        "title": "Source data",
        "dataKey": SOURCE_KEY,
        "columns": column_defs,
        "searchable": True,
    }

    if not _has_page(pages, "data", "uploaded data", "source data"):
        # Prefer a dedicated Data page even if the dashboard already shows a table.
        pages.append(
            {
                "id": "data",
                "title": "Data",
                "subtitle": "Uploaded rows",
                "blocks": [dict(table_block)],
            }
        )

    if not _has_page(pages, "analytics", "analytic"):
        blocks = list(analytics_charts) if analytics_charts else list(dash_charts)
        if not blocks:
            blocks = [
                {
                    "type": "barChart",
                    "title": "Top values",
                    "dataKey": "chart_analytics_top",
                    "xAxisKey": profile.get("primaryLabel") or "name",
                    "series": [
                        {
                            "dataKey": profile.get("primaryMeasure") or "value",
                            "name": "Value",
                        }
                    ],
                }
            ]
        pages.append(
            {
                "id": "analytics",
                "title": "Analytics",
                "subtitle": "Aggregates from source",
                "blocks": blocks,
            }
        )

    if include_predict and not _has_page(pages, "predict", "forecast", "what-if"):
        pages.append(
            {
                "id": "predict",
                "title": "Predict",
                "subtitle": "What-if scenarios on numeric columns",
                "blocks": [{"type": "text", "content": "", "hidden": True}],
            }
        )

    nav = _rebuild_upload_navigation(pages)
    by_id = {str(p.get("id") or ""): p for p in pages}
    ordered_pages = []
    seen = set()
    for item in nav:
        pid = str(item.get("pageId") or "")
        page = by_id.get(pid)
        if page and pid not in seen:
            ordered_pages.append(page)
            seen.add(pid)
    for page in pages:
        pid = str(page.get("id") or "")
        if pid not in seen:
            ordered_pages.append(page)
            seen.add(pid)
    out["pages"] = ordered_pages
    out["navigation"] = nav
    return out


_SUPPORT_CHART_KEYS = frozenset({
    "chart_dashboard_by_status",
    "chart_dashboard_by_priority",
    "chart_analytics_volume_trend",
    "chart_analytics_by_category",
    "chart_analytics_by_agent",
})


def _strip_llm_charts(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        if block.get("type") in ("lineChart", "barChart", "pieChart"):
            dk = str(block.get("dataKey") or "")
            if dk not in _SUPPORT_CHART_KEYS:
                continue
        out.append(block)
    return out


def _dashboard_kpi_items_for_upload(
    defn: Dict[str, Any],
    profile: Dict[str, Any],
    *,
    requirement: str = "",
    prd: str = "",
) -> List[Dict[str, Any]]:
    from app_builder.services.kpi_registry import dashboard_kpi_items_from_prompt
    from app_builder.services.page_layout_intent import resolve_dashboard_page_id

    pages = defn.get("pages") or []
    nav = defn.get("navigation") or []
    dash_id = resolve_dashboard_page_id(
        [(str(p.get("id") or ""), str(p.get("title") or "")) for p in pages if isinstance(p, dict)],
        [str(n.get("pageId") or "") for n in nav if isinstance(n, dict)],
    ) or "dashboard"
    dash_title = next(
        (str(p.get("title") or "Dashboard") for p in pages if isinstance(p, dict) and str(p.get("id")) == dash_id),
        "Dashboard",
    )
    prompt_items = dashboard_kpi_items_from_prompt(
        prd=prd,
        requirement=requirement,
        page_title=dash_title,
        page_id=dash_id,
    )
    if len(prompt_items) >= 2:
        return prompt_items
    return _kpi_items_for_profile(profile)


_KPI_COLORS = ("primary", "success", "warning", "error", "info", "default")


def _llm_kpi_items(page: Dict[str, Any]) -> tuple[List[Dict[str, Any]], str]:
    """Keep KPI names and keys the model generated for this page."""
    for block in page.get("blocks") or []:
        if not isinstance(block, dict) or block.get("type") != "kpiRow":
            continue
        items: List[Dict[str, Any]] = []
        for i, item in enumerate(block.get("items") or []):
            if not isinstance(item, dict):
                continue
            label = str(item.get("label") or "").strip()
            if not label:
                continue
            key = str(item.get("valueKey") or "").strip() or re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
            color = str(item.get("color") or "")
            items.append(
                {
                    "label": label,
                    "valueKey": key or f"metric_{i}",
                    "color": color if color in _KPI_COLORS else _KPI_COLORS[i % len(_KPI_COLORS)],
                }
            )
        if items:
            return items[:8], str(block.get("dataKey") or "kpis_dashboard")
    return [], ""


def _column_fields(column_defs: List[Dict[str, Any]]) -> List[str]:
    return [str(c.get("field") or "") for c in column_defs if isinstance(c, dict) and c.get("field")]


def _bind_upload_chart(
    block: Dict[str, Any],
    profile: Dict[str, Any],
    column_defs: List[Dict[str, Any]],
    page_id: str,
    index: int,
) -> Dict[str, Any]:
    """Keep the model chart name and key, and point series at uploaded columns."""
    fields = set(_column_fields(column_defs))
    label = str(profile.get("primaryLabel") or "")
    category = str(profile.get("primaryCategory") or "")
    measure = str(profile.get("primaryMeasure") or "")
    out = dict(block)
    out["dataKey"] = str(out.get("dataKey") or f"chart_{page_id}_{index}")
    if out.get("type") == "pieChart":
        cat = str(out.get("categoryKey") or "")
        if cat not in fields:
            out["categoryKey"] = category or label
        val = str(out.get("valueKey") or "")
        if val not in fields and val != "_count":
            out["valueKey"] = measure or "_count"
        return out
    x_key = str(out.get("xAxisKey") or "")
    if x_key not in fields:
        out["xAxisKey"] = label or category or x_key or "name"
    series = []
    for item in out.get("series") or []:
        if not isinstance(item, dict):
            continue
        key = str(item.get("dataKey") or "")
        if key not in fields:
            key = measure or key or "value"
        series.append({**item, "dataKey": key, "name": item.get("name") or key.replace("_", " ").title()})
    if not series and measure:
        series = [{"dataKey": measure, "name": measure.replace("_", " ").title()}]
    out["series"] = series
    return out


def _bind_upload_table(
    block: Dict[str, Any],
    column_defs: List[Dict[str, Any]],
    data_key: str,
) -> Dict[str, Any]:
    """Show uploaded columns, keeping headers the model named for matching fields."""
    headers = {}
    for col in block.get("columns") or []:
        if isinstance(col, dict) and col.get("field") and col.get("header"):
            headers[str(col.get("field"))] = str(col.get("header"))
    columns = [
        {**col, "header": headers.get(str(col.get("field")), col.get("header"))}
        for col in column_defs
    ]
    return {
        **block,
        "type": "dataTable",
        "dataKey": str(block.get("dataKey") or data_key),
        "columns": columns,
        "searchable": True,
        "title": block.get("title") or "Uploaded data",
    }


def _enforce_upload_profile_layout(
    defn: Dict[str, Any],
    profile: Dict[str, Any],
    column_defs: List[Dict[str, Any]],
    *,
    requirement: str = "",
    prd: str = "",
) -> Dict[str, Any]:
    """Replace LLM KPI/chart blocks with upload-profile bindings (manufacturing, vendor, inventory)."""
    if is_support_ticket_profile(profile):
        return _enforce_support_upload_layout(
            defn, profile, column_defs, requirement=requirement, prd=prd
        )

    from app_builder.services.kpi_registry import resolve_dashboard_kpi_data_key

    dash_charts = _chart_blocks_for_profile(profile, "dashboard")[:2]
    analytics_charts = _chart_blocks_for_profile(profile, "analytics")
    kpi_items = _dashboard_kpi_items_for_upload(
        defn, profile, requirement=requirement, prd=prd
    )
    kpi_data_key = resolve_dashboard_kpi_data_key(defn)
    table_block = {
        "type": "dataTable",
        "title": "Source data",
        "dataKey": SOURCE_KEY,
        "columns": column_defs,
        "searchable": True,
    }

    new_pages: List[Dict[str, Any]] = []
    for page in defn.get("pages") or []:
        if not isinstance(page, dict):
            new_pages.append(page)
            continue
        pid = str(page.get("id") or "")
        page_title = str(page.get("title") or "").lower()

        is_home = pid == str((defn.get("pages") or [{}])[0].get("id") or "") if defn.get("pages") else False
        has_dashboard = any(
            isinstance(p, dict) and str(p.get("id") or "") == "dashboard"
            for p in (defn.get("pages") or [])
        )
        if (
            pid == "dashboard"
            or (not pid and "dashboard" in page_title)
            or "overview" in page_title
            or page_title in ("home", "overview")
            or (is_home and not has_dashboard and "analytic" not in page_title and "report" not in page_title)
        ):
            llm_items, llm_key = _llm_kpi_items(page)
            items = list(llm_items or kpi_items)
            have = {str(item.get("label") or "").strip().lower() for item in items}
            for extra in kpi_items:
                label = str(extra.get("label") or "").strip()
                if label and label.lower() not in have:
                    items.append(extra)
                    have.add(label.lower())
            items = items[:8]
            charts = [
                _bind_upload_chart(b, profile, column_defs, pid or "dashboard", i)
                for i, b in enumerate(page.get("blocks") or [])
                if isinstance(b, dict) and b.get("type") in ("lineChart", "barChart", "pieChart")
            ]
            tables = [
                _bind_upload_table(b, column_defs, SOURCE_KEY)
                for b in page.get("blocks") or []
                if isinstance(b, dict) and b.get("type") == "dataTable"
            ]
            new_pages.append(
                {
                    **page,
                    "id": pid or "dashboard",
                    "blocks": [
                        {"type": "kpiRow", "dataKey": llm_key or kpi_data_key, "items": items},
                        *(charts or dash_charts),
                        *(tables or [table_block]),
                    ],
                }
            )
        elif pid == "analytics" or "analytic" in page_title:
            charts = [
                _bind_upload_chart(b, profile, column_defs, pid or "analytics", i)
                for i, b in enumerate(page.get("blocks") or [])
                if isinstance(b, dict) and b.get("type") in ("lineChart", "barChart", "pieChart")
            ]
            blocks = charts or (list(analytics_charts) if analytics_charts else list(dash_charts))
            new_pages.append({**page, "blocks": blocks})
        elif pid == "data":
            tables = [
                _bind_upload_table(b, column_defs, SOURCE_KEY)
                for b in page.get("blocks") or []
                if isinstance(b, dict) and b.get("type") == "dataTable"
            ]
            new_pages.append({**page, "blocks": tables or [table_block]})
        elif pid in ("reports",) or "report" in page_title:
            charts = [
                _bind_upload_chart(b, profile, column_defs, pid or "reports", i)
                for i, b in enumerate(page.get("blocks") or [])
                if isinstance(b, dict) and b.get("type") in ("lineChart", "barChart", "pieChart")
            ]
            if charts:
                new_pages.append({**page, "blocks": charts})
            else:
                src = list(analytics_charts[:2]) if analytics_charts else list(dash_charts[:1])
                blocks = []
                for block in src:
                    nb = dict(block)
                    dk = str(nb.get("dataKey") or "chart")
                    nb["dataKey"] = (
                        dk.replace("chart_analytics_", "chart_reports_")
                        .replace("chart_dashboard_", "chart_reports_")
                    )
                    if nb["dataKey"] == dk:
                        nb["dataKey"] = f"chart_reports_{dk}"
                    blocks.append(nb)
                if blocks:
                    new_pages.append({**page, "blocks": blocks})
                else:
                    new_pages.append({**page, "blocks": [table_block]})
        else:
            kept = []
            for b in page.get("blocks") or []:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "kpiRow":
                    continue
                if b.get("type") in ("lineChart", "barChart", "pieChart"):
                    kept.append(_bind_upload_chart(b, profile, column_defs, pid or "page", len(kept)))
                elif b.get("type") == "dataTable":
                    kept.append(_bind_upload_table(b, column_defs, f"table_{pid or 'page'}"))
                else:
                    kept.append(b)
            if not kept:
                kept = [{**table_block, "dataKey": f"table_{pid or 'page'}"}]
            new_pages.append({**page, "blocks": kept})

    out = dict(defn)
    out["pages"] = new_pages
    return out


def _enforce_support_upload_layout(
    defn: Dict[str, Any],
    profile: Dict[str, Any],
    column_defs: List[Dict[str, Any]],
    *,
    requirement: str = "",
    prd: str = "",
) -> Dict[str, Any]:
    """Replace LLM chart blocks with upload-derived support charts and canonical KPI keys."""
    if not is_support_ticket_profile(profile):
        return defn
    from app_builder.services.kpi_registry import (
        dashboard_kpi_items_from_prompt,
        merge_prompt_labels_onto_canonical,
        resolve_dashboard_kpi_data_key,
    )
    from app_builder.services.page_layout_intent import resolve_dashboard_page_id

    dash_charts, analytics_charts = support_chart_blocks(profile)
    pages_in = defn.get("pages") or []
    nav_in = defn.get("navigation") or []
    dash_id = resolve_dashboard_page_id(
        [(str(p.get("id") or ""), str(p.get("title") or "")) for p in pages_in if isinstance(p, dict)],
        [str(n.get("pageId") or "") for n in nav_in if isinstance(n, dict)],
    ) or "dashboard"
    dash_title = next(
        (str(p.get("title") or "Dashboard") for p in pages_in if isinstance(p, dict) and str(p.get("id")) == dash_id),
        "Dashboard",
    )
    prompt_items = dashboard_kpi_items_from_prompt(
        prd=prd,
        requirement=requirement,
        page_title=dash_title,
        page_id=dash_id,
    )
    kpi_items = merge_prompt_labels_onto_canonical(support_kpi_items(), prompt_items)
    kpi_data_key = resolve_dashboard_kpi_data_key(defn)
    new_pages: List[Dict[str, Any]] = []
    for page in defn.get("pages") or []:
        if not isinstance(page, dict):
            new_pages.append(page)
            continue
        pid = str(page.get("id") or "")
        blocks = list(page.get("blocks") or [])
        if pid == dash_id or pid == "dashboard":
            kept = _strip_llm_charts(blocks)
            kept = [b for b in kept if not (isinstance(b, dict) and b.get("type") == "kpiRow")]
            has_table = any(isinstance(b, dict) and b.get("type") == "dataTable" for b in kept)
            rebuilt: List[Dict[str, Any]] = [
                {"type": "kpiRow", "dataKey": kpi_data_key, "items": kpi_items},
                *dash_charts,
            ]
            if has_table:
                rebuilt.extend(b for b in kept if isinstance(b, dict) and b.get("type") == "dataTable")
            else:
                rebuilt.append(
                    {
                        "type": "dataTable",
                        "title": "Dashboard records",
                        "dataKey": SOURCE_KEY,
                        "columns": column_defs,
                        "searchable": True,
                    }
                )
            new_pages.append({**page, "blocks": rebuilt})
        elif pid == "analytics":
            new_pages.append({**page, "blocks": list(analytics_charts)})
        elif pid == "data":
            new_pages.append(
                {
                    **page,
                    "blocks": [
                        {
                            "type": "dataTable",
                            "title": "Source data",
                            "dataKey": SOURCE_KEY,
                            "columns": column_defs,
                            "searchable": True,
                        }
                    ],
                }
            )
        elif pid in ("reports",) or "report" in str(page.get("title") or "").lower():
            blocks = []
            for block in list(analytics_charts[:2]) or list(dash_charts[:1]):
                nb = dict(block)
                dk = str(nb.get("dataKey") or "chart")
                nb["dataKey"] = dk.replace("chart_analytics_", "chart_reports_").replace(
                    "chart_dashboard_", "chart_reports_"
                )
                if nb["dataKey"] == dk:
                    nb["dataKey"] = f"chart_reports_{dk}"
                blocks.append(nb)
            if not blocks:
                blocks = [
                    {
                        "type": "dataTable",
                        "title": "Source data",
                        "dataKey": "table_reports",
                        "columns": column_defs,
                        "searchable": True,
                    }
                ]
            new_pages.append({**page, "blocks": blocks})
        else:
            kept = [b for b in (page.get("blocks") or []) if isinstance(b, dict)]
            if not kept and pid not in ("predict", "observability"):
                kept = [
                    {
                        "type": "dataTable",
                        "title": "Source data",
                        "dataKey": f"table_{pid or 'page'}",
                        "columns": column_defs,
                        "searchable": True,
                    }
                ]
            new_pages.append({**page, "blocks": kept or page.get("blocks") or []})
    out = dict(defn)
    out["pages"] = new_pages
    return out


def _patch_dashboard(defn: Dict[str, Any], profile: Dict[str, Any]) -> Dict[str, Any]:
    pages = list(defn.get("pages") or [])
    kpi_items = _kpi_items_for_profile(profile)
    new_pages = []
    for page in pages:
        if not isinstance(page, dict) or str(page.get("id") or "") != "dashboard":
            new_pages.append(page)
            continue
        blocks = list(page.get("blocks") or [])
        has_kpi = any(isinstance(b, dict) and b.get("type") == "kpiRow" for b in blocks)
        has_chart = any(
            isinstance(b, dict) and b.get("type") in ("lineChart", "barChart", "pieChart") for b in blocks
        )
        if not has_kpi:
            insert_at = 0
            if blocks and isinstance(blocks[0], dict) and blocks[0].get("type") == "dataTable":
                insert_at = 1
            blocks.insert(
                insert_at,
                {"type": "kpiRow", "dataKey": "kpis_dashboard", "items": kpi_items},
            )
        else:
            for i, block in enumerate(blocks):
                if isinstance(block, dict) and block.get("type") == "kpiRow":
                    blocks[i] = {**block, "dataKey": "kpis_dashboard", "items": kpi_items}
        if not has_chart:
            blocks.extend(_chart_blocks_for_profile(profile, "dashboard")[:2])
        new_pages.append({**page, "blocks": blocks})
    out = dict(defn)
    out["pages"] = new_pages
    return out


def apply_upload_driven_app(
    defn: Dict[str, Any],
    *,
    rows: List[Dict[str, Any]],
    column_defs: List[Dict[str, Any]],
    requirement: str = "",
    prd: str = "",
) -> Dict[str, Any]:
    """Attach dataProfile and ensure pages/KPIs/charts map to uploaded columns."""
    if not rows or not column_defs:
        return defn

    profile = profile_columns(rows, column_defs)
    typed_cols = apply_column_types(column_defs, profile)
    out = dict(defn)
    meta = dict(out.get("meta") or {})
    meta["dataProfile"] = profile
    meta["dataModel"] = "upload_profile_v1"
    meta.setdefault("dataTruth", meta.get("dataSource") or "upload")

    if is_support_ticket_profile(profile):
        if str(meta.get("domain") or "").lower() not in ("manufacturing", "retail"):
            meta["domain"] = "others"
    caps = list(meta.get("capabilities") or [])
    caps = [c for c in caps if c != "sap_similar_tickets"]
    if _wants_predict(requirement) or len(profile.get("measures") or []) >= 2 or is_support_ticket_profile(profile):
        for c in ("predict", "rag_chat", "rag_export"):
            if c not in caps:
                caps.append(c)
        meta["capabilities"] = caps

    meta["sourceDatasets"] = [
        {
            "id": "uploaded_template",
            "dataKey": SOURCE_KEY,
            "title": meta.get("uploadedFile") or "Uploaded data",
            "columns": typed_cols,
        }
    ]
    out["meta"] = meta

    out = align_pages_to_prompt_screens(out, requirement)
    pages = out.get("pages") or []
    if not pages:
        scaffolded_pages, nav = _scaffold_pages(profile, typed_cols, requirement)
        out["pages"] = scaffolded_pages
        out["navigation"] = nav
        out = align_pages_to_prompt_screens(out, requirement)
    else:
        if is_support_ticket_profile(profile):
            out = _enforce_support_upload_layout(
                out, profile, typed_cols, requirement=requirement, prd=prd
            )
        elif out.get("pages"):
            out = _enforce_upload_profile_layout(
                out, profile, typed_cols, requirement=requirement, prd=prd
            )
        else:
            out = _patch_dashboard(out, profile)
        out = _ensure_nav_and_secondary_pages(out, profile, typed_cols, requirement)
        if _wants_predict(requirement):
            nav = list(out.get("navigation") or [])
            if not any(str(n.get("pageId")) == "predict" for n in nav if isinstance(n, dict)):
                nav.append({"label": "Predict", "path": "/predict", "icon": "TrendingUp", "pageId": "predict"})
                out["navigation"] = nav
                pages = list(out.get("pages") or [])
                if not any(str(p.get("id")) == "predict" for p in pages if isinstance(p, dict)):
                    pages.append(
                        {
                            "id": "predict",
                            "title": "Predict",
                            "subtitle": "What-if scenarios",
                            "blocks": [{"type": "text", "content": "", "hidden": True}],
                        }
                    )
                out["pages"] = pages

    return out