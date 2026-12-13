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


def _field_set(profile: Dict[str, Any]) -> set:
    return {
        str(c.get("field") or "")
        for c in (profile.get("columns") or [])
        if isinstance(c, dict) and c.get("field")
    }


def _source_field_for_kpi(
    value_key: str,
    label: str,
    profile: Dict[str, Any],
) -> str:
    """Map a dashboard KPI aggregate key/label onto an uploaded numeric column."""
    fields = _field_set(profile)
    blob = f"{value_key} {label}".lower()
    candidates: List[str] = []
    if re.search(r"on[-_ ]?time|otd|\bdelivery\b", blob):
        candidates = [
            "on_time_delivery_pct",
            "otd_pct",
            "delivery_pct",
            "on_time_pct",
        ]
    elif re.search(r"defect|scrap|reject|quality", blob):
        candidates = ["defect_rate_pct", "defect_pct", "scrap_rate", "reject_rate"]
    elif re.search(r"spend|procurement|revenue|amount|cost", blob):
        candidates = [
            "annual_spend_inr_lakh",
            "spend",
            "amount",
            "order_value",
            "procurement_spend",
            "revenue",
        ]
    elif re.search(r"rating|score", blob):
        candidates = [f for f in fields if "rating" in f or "score" in f]
    elif re.search(r"order|po\b", blob):
        candidates = ["purchase_orders", "orders", "po_count", "order_count"]
    elif re.search(r"lead.?time", blob):
        candidates = ["lead_time_days", "lead_time", "avg_lead_time"]
    elif re.search(r"quantity|units|on_hand|stock", blob):
        candidates = ["quantity_on_hand", "quantity", "units", "on_hand"]
    for field in candidates:
        if field in fields:
            return field
    # Prefer profile measures that match tokens in the KPI.
    for measure in profile.get("measures") or []:
        m = str(measure)
        if m in fields and any(tok and tok in m for tok in re.findall(r"[a-z0-9]+", blob) if len(tok) > 3):
            return m
    primary = str(profile.get("primaryMeasure") or "")
    if primary in fields:
        return primary
    rates = [str(c.get("field")) for c in profile.get("columns") or [] if isinstance(c, dict) and c.get("role") == "rate"]
    for r in rates:
        if r in fields:
            return r
    return ""


def _dashboard_charts_from_kpis(
    kpi_items: List[Dict[str, Any]],
    profile: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Three overview charts tied to dashboard KPIs — generic manufacturing layout."""
    category = str(profile.get("primaryCategory") or "")
    label_dim = str(profile.get("primaryLabel") or "")
    fields = _field_set(profile)
    if category not in fields:
        category = next((f for f in ("category", "status", "risk_level", "warehouse") if f in fields), "")
    if label_dim not in fields:
        label_dim = next(
            (f for f in ("vendor_name", "name", "sku", "product", "machine") if f in fields),
            category,
        )

    charts: List[Dict[str, Any]] = []
    used_series: set = set()
    for i, item in enumerate(kpi_items[:3]):
        if not isinstance(item, dict):
            continue
        series = _source_field_for_kpi(
            str(item.get("valueKey") or ""),
            str(item.get("label") or ""),
            profile,
        )
        if not series or series in used_series:
            continue
        used_series.add(series)
        series_name = series.replace("_", " ").title()
        kpi_label = str(item.get("label") or series_name)
        # Spend / totals → distribution; rates / quality → compare by category or entity.
        if re.search(r"spend|amount|revenue|cost|procurement", series, re.I):
            if category:
                charts.append(
                    {
                        "type": "pieChart",
                        "title": f"{kpi_label} by {category.replace('_', ' ')}",
                        "dataKey": f"chart_dashboard_kpi_{i}_{category}",
                        "categoryKey": category,
                        "valueKey": series,
                    }
                )
            elif label_dim:
                charts.append(
                    {
                        "type": "barChart",
                        "title": f"{kpi_label} by {label_dim.replace('_', ' ')}",
                        "dataKey": f"chart_dashboard_kpi_{i}_{label_dim}",
                        "xAxisKey": label_dim,
                        "series": [{"dataKey": series, "name": series_name}],
                    }
                )
        else:
            x_key = category or label_dim
            if not x_key:
                continue
            charts.append(
                {
                    "type": "barChart",
                    "title": f"{kpi_label} by {x_key.replace('_', ' ')}",
                    "dataKey": f"chart_dashboard_kpi_{i}_{x_key}",
                    "xAxisKey": x_key,
                    "series": [{"dataKey": series, "name": series_name}],
                }
            )
    # If fewer than 3 KPI charts, pad with profile defaults (still ≤3).
    if len(charts) < 3:
        for block in _chart_blocks_for_profile(profile, "dashboard"):
            if len(charts) >= 3:
                break
            dk = str(block.get("dataKey") or "")
            if any(str(c.get("dataKey")) == dk for c in charts):
                continue
            charts.append(block)
    return charts[:3]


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
    if page_id == "analytics":
        return _default_analytics_line_charts(profile)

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
    from app_builder.services.kpi_registry import dashboard_kpi_items_from_prompt

    prompt_kpis = dashboard_kpi_items_from_prompt(requirement=requirement, page_title="Dashboard", page_id="dashboard")
    kpi_items = prompt_kpis or _kpi_items_for_profile(profile)
    if is_support_ticket_profile(profile):
        dash_charts, analytics_charts = support_chart_blocks(profile)
    else:
        dash_charts = _dashboard_charts_from_kpis(kpi_items, profile) or _chart_blocks_for_profile(
            profile, "dashboard"
        )[:3]
        analytics_charts = _chart_blocks_for_profile(profile, "analytics")

    prompt_analytics = _analytics_charts_from_prompt(requirement, profile)
    # Prefer prompt Trend charts; otherwise profile analytics — never invent a junk "Top values" chart.
    analytics_blocks = prompt_analytics or analytics_charts
    pages: List[Dict[str, Any]] = [
        {
            "id": "dashboard",
            "title": "Dashboard",
            "subtitle": "KPIs and uploaded rows",
            "blocks": [
                {"type": "kpiRow", "dataKey": "kpis_dashboard", "items": kpi_items},
                *dash_charts,
                # Table on dashboard by default — no extra Data nav item.
                {
                    "type": "dataTable",
                    "title": "Source data",
                    "dataKey": SOURCE_KEY,
                    "columns": column_defs,
                    "searchable": True,
                },
            ],
        },
        {
            "id": "analytics",
            "title": "Analytics",
            "subtitle": "Trends from uploaded rows",
            "blocks": analytics_blocks,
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
    # Never drop an existing Dashboard when prompt prose only listed Analytics/Predict.
    screen_ids = {str(s.get("id") or "") for s in screens}
    if "dashboard" not in screen_ids and any(
        isinstance(p, dict) and str(p.get("id") or "") == "dashboard" for p in (defn.get("pages") or [])
    ):
        screens = [{"id": "dashboard", "title": "Dashboard", "purpose": "Dashboard"}, *screens]

    def _page_is_junk(p: Dict[str, Any]) -> bool:
        title = str(p.get("title") or "")
        pid = str(p.get("id") or "")
        return bool(
            re.search(r"exact name|^\(|\):$", title, re.I)
            or pid in {"exact_names", "order"}
        )

    pages_in = [p for p in (defn.get("pages") or []) if isinstance(p, dict)]
    by_id = {str(p.get("id") or ""): p for p in pages_in}
    by_title = {str(p.get("title") or "").strip().lower(): p for p in pages_in}

    # LLM often mis-parses "Screens (exact names..." into junk page ids — reuse that content.
    salvage = next(
        (
            p
            for p in pages_in
            if _page_is_junk(p)
            and any(
                isinstance(b, dict) and b.get("type") in ("kpiRow", "dataTable", "barChart", "pieChart", "lineChart")
                for b in (p.get("blocks") or [])
            )
        ),
        None,
    )

    aligned: List[Dict[str, Any]] = []
    used: set = set()
    for i, screen in enumerate(screens):
        sid = str(screen.get("id") or "")
        title = str(screen.get("title") or sid)
        existing = by_id.get(sid) or by_title.get(title.lower())
        if existing and not _page_is_junk(existing):
            page = {**existing, "id": sid or existing.get("id"), "title": title}
        elif sid in {"dashboard", "home", "overview"} and salvage is not None:
            page = {**salvage, "id": sid, "title": title}
            used.add(str(salvage.get("id") or ""))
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
        if extra and extra_id not in used and not _page_is_junk(extra):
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


def _prompt_screen_ids(requirement: str) -> List[str]:
    from app_builder.services.app_definition_generator import extract_screens_from_plan

    screens = extract_screens_from_plan(requirement=requirement or "")
    return [str(s.get("id") or "") for s in screens if s.get("id")]


def _pick_profile_field(profile: Dict[str, Any], *candidates: str) -> str:
    fields = {
        str(c.get("field") or "")
        for c in (profile.get("columns") or [])
        if isinstance(c, dict) and c.get("field")
    }
    for cand in candidates:
        if cand in fields:
            return cand
    for cand in candidates:
        for field in fields:
            if cand and cand in field:
                return field
    return ""


def _ensure_trend_in_title(title: str) -> str:
    """Analytics chart titles always include Trend (generation contract + prompt parse)."""
    raw = (title or "").strip().rstrip(".")
    if not raw:
        return raw
    if re.search(r"\btrend\b", raw, re.I):
        return raw
    # Insert before trailing "by <dimension>" when present: "Value by Category" → "Value Trend by Category"
    m = re.search(r"(?i)^(.+?)\s+(by\s+.+)$", raw)
    if m:
        return f"{m.group(1).rstrip()} Trend {m.group(2)}"
    return f"{raw} Trend"


def _analytics_trend_x_key(profile: Dict[str, Any], title: str = "") -> str:
    """Prefer a time axis for trend analysis; else the dimension named in the title."""
    low = (title or "").lower()
    date_f = str(profile.get("dateField") or "") or _pick_profile_field(
        profile, "date", "period", "week", "timestamp"
    )
    month_f = _pick_profile_field(profile, "month")
    if date_f:
        return "period"
    if month_f:
        # Template sheets often use Month labels (Jan, Feb) instead of dates.
        return month_f
    category = str(profile.get("primaryCategory") or "") or _pick_profile_field(
        profile, "category", "status", "risk_level", "warehouse"
    )
    label = str(profile.get("primaryLabel") or "") or _pick_profile_field(
        profile, "material", "vendor_name", "name", "sku", "item"
    )
    if "warehouse" in low:
        return _pick_profile_field(profile, "warehouse") or category or label or "period"
    if "material" in low:
        return _pick_profile_field(profile, "material", "sku", "name") or label or category or "period"
    if "risk" in low:
        return _pick_profile_field(profile, "risk_level") or category or "period"
    if "categor" in low:
        return category or label or "period"
    return category or label or "period"


def _analytics_series_keys(title: str, profile: Dict[str, Any]) -> List[str]:
    """Map an Analytics chart title onto one or more uploaded series fields."""
    low = (title or "").lower()
    measure = str(profile.get("primaryMeasure") or "") or _pick_profile_field(
        profile, "stock_qty", "inventory_value_inr", "annual_spend_inr_lakh", "spend", "amount"
    )
    fields = {
        str(c.get("field") or "")
        for c in (profile.get("columns") or [])
        if isinstance(c, dict) and c.get("field")
    }

    def _best_field(*cands: str) -> str:
        hit = _pick_profile_field(profile, *cands)
        if hit:
            return hit
        # Fuzzy: any uploaded field whose name shares key tokens with the title.
        tokens = [t for t in re.split(r"[^a-z0-9]+", low) if len(t) > 2 and t not in {"trend", "by", "the", "and"}]
        scored: List[tuple[int, str]] = []
        for field in fields:
            score = sum(1 for t in tokens if t in field)
            if score:
                scored.append((score, field))
        if scored:
            scored.sort(key=lambda x: (-x[0], x[1]))
            return scored[0][1]
        return ""

    if "defect" in low:
        return [_best_field("defect_rate_pct", "defect_pct") or "defect_rate_pct"]
    if "on-time" in low or "otd" in low or "delivery" in low:
        return [_best_field("on_time_delivery_pct", "otd_pct") or "on_time_delivery_pct"]
    if "spend" in low or "procurement" in low:
        return [_best_field("annual_spend_inr_lakh", "spend", measure) or measure or "annual_spend_inr_lakh"]
    if "lead time" in low or "lead_time" in low:
        return [_best_field("lead_time_days", "lead_time") or "lead_time_days"]
    if "aging" in low:
        return [_best_field("inventory_aging_days", "aging_days", "aging") or measure]
    if "stockout" in low or ("incident" in low and "ticket" not in low):
        return [_best_field("stockout_incidents", "stockout", "incidents") or measure]
    if "inventory value" in low or re.search(r"\bvalue\b", low):
        series = _best_field(
            "inventory_value_inr",
            "inventory_value",
            "stock_value",
            "stock_qty",
            measure,
        ) or measure
        return [series] if series else []
    if "reorder" in low or ("stock" in low and "vs" in low):
        stock = _best_field("stock_qty", "quantity_on_hand", "quantity") or "stock_qty"
        reorder = _best_field("reorder_level", "reorder_point") or "reorder_level"
        return [stock, reorder]
    if "stock" in low or "quantity" in low or "qty" in low:
        series = _best_field("stock_qty", "quantity_on_hand", "quantity") or measure
        return [series] if series else []
    # Generic: title tokens → best matching numeric column, else primary measure.
    fuzzy = _best_field()
    return [fuzzy or measure or "value"] if (fuzzy or measure or "value") else []


def _default_analytics_line_charts(profile: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Three trend line charts from the upload profile when the prompt lists fewer."""
    measure = str(profile.get("primaryMeasure") or "") or _pick_profile_field(
        profile, "stock_qty", "annual_spend_inr_lakh", "spend", "amount"
    )
    category = str(profile.get("primaryCategory") or "") or _pick_profile_field(
        profile, "category", "status", "risk_level"
    )
    label = str(profile.get("primaryLabel") or "") or _pick_profile_field(
        profile, "material", "vendor_name", "name", "sku"
    )
    x_key = _analytics_trend_x_key(profile)
    candidates: List[tuple[str, List[str]]] = []
    stock = _pick_profile_field(profile, "stock_qty", "quantity_on_hand")
    reorder = _pick_profile_field(profile, "reorder_level", "reorder_point")
    if stock and reorder:
        candidates.append(
            (
                _ensure_trend_in_title(
                    f"Stock Quantity vs Reorder Level by {label or category or 'item'}"
                ),
                [stock, reorder],
            )
        )
    if measure:
        candidates.append(
            (
                _ensure_trend_in_title(
                    f"{measure.replace('_', ' ').title()} by {category or label or 'category'}"
                ),
                [measure],
            )
        )
    lead = _pick_profile_field(profile, "lead_time_days", "lead_time")
    if lead:
        candidates.append(
            (
                _ensure_trend_in_title(
                    f"Average Lead Time by {_pick_profile_field(profile, 'warehouse') or category or 'group'}"
                ),
                [lead],
            )
        )
    otd = _pick_profile_field(profile, "on_time_delivery_pct")
    if otd:
        candidates.append((_ensure_trend_in_title(f"On-Time Delivery by {category or label}"), [otd]))
    defect = _pick_profile_field(profile, "defect_rate_pct")
    if defect:
        candidates.append((_ensure_trend_in_title(f"Defect Rate by {category or label}"), [defect]))
    if not candidates and measure:
        candidates.append((_ensure_trend_in_title(f"{measure.replace('_', ' ').title()} over time"), [measure]))

    blocks: List[Dict[str, Any]] = []
    for title, series_keys in candidates[:3]:
        series_keys = [k for k in series_keys if k]
        if not series_keys:
            continue
        slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:48] or f"trend_{len(blocks)}"
        blocks.append(
            {
                "type": "lineChart",
                "title": title,
                "dataKey": f"chart_analytics_{slug}",
                "xAxisKey": x_key,
                "series": [
                    {"dataKey": key, "name": key.replace("_", " ").title()} for key in series_keys
                ],
            }
        )
    return blocks


def _analytics_chart_titles_from_text(text: str) -> List[str]:
    """Titles from Analytics numbered lists and PRD `Line chart: …` lines."""
    req = text or ""
    titles: List[str] = []
    seen: set[str] = set()

    def add(raw: str) -> None:
        title = re.split(r"\s+[—\-–]\s+", (raw or "").strip(), maxsplit=1)[0].strip().rstrip(".")
        title = re.sub(r"^(?:line|bar|donut|pie)\s+chart\s*:\s*", "", title, flags=re.I).strip()
        if not title:
            return
        low = title.lower()
        if re.match(r"^(dashboard|analytics|predict|observability|data)\b", low):
            return
        if re.search(r"\bonly these\b|\bno other\b|\bno kpi\b", low):
            return
        key = low
        if key in seen:
            return
        seen.add(key)
        titles.append(title)

    m = re.search(
        r"(?is)(?:^|\n)\s*analytics\s*[—\-–:][^\n]*\n"
        r"((?:\s*\d+[\.\)]\s*.+\n?)+?)"
        r"(?=\n\s*(?:predict|observability|dashboard|use only)\b|\Z)",
        req,
    )
    if m:
        for line in re.findall(r"(?m)^\s*\d+[\.\)]\s*(.+)$", m.group(1)):
            add(line)
    # PRD markdown: **Charts:** / Line chart: Total Inventory Value Trend
    for line in re.findall(
        r"(?im)^\s*(?:[-*•]\s+)?(?:line|bar|donut|pie)\s+chart\s*:\s*(.+)$",
        req,
    ):
        add(line)
    if not titles:
        for line in re.findall(
            r"(?m)^\s*\d+[\.\)]\s*(.+(?:\btrend\b|\bby\b|\bvs\b).+)$",
            req,
            flags=re.I,
        ):
            add(line)
    return titles


def _analytics_charts_from_prompt(
    requirement: str,
    profile: Dict[str, Any],
    *,
    prd: str = "",
) -> List[Dict[str, Any]]:
    """Build exactly three Analytics line charts with Trend in each title."""
    titles = _analytics_chart_titles_from_text(f"{requirement or ''}\n{prd or ''}")
    blocks: List[Dict[str, Any]] = []
    for i, raw_title in enumerate(titles):
        series_keys = [k for k in _analytics_series_keys(raw_title, profile) if k]
        if not series_keys:
            continue
        title = _ensure_trend_in_title(raw_title)
        slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:48] or f"chart_{i}"
        x_key = _analytics_trend_x_key(profile, title)
        blocks.append(
            {
                "type": "lineChart",
                "title": title,
                "dataKey": f"chart_analytics_{slug}",
                "xAxisKey": x_key or "period",
                "series": [
                    {
                        "dataKey": key,
                        "name": key.replace("_", " ").title(),
                    }
                    for key in series_keys
                ],
            }
        )
        if len(blocks) >= 3:
            break

    if len(blocks) < 3:
        seen = {str(b.get("dataKey") or "") for b in blocks}
        for extra in _default_analytics_line_charts(profile):
            if len(blocks) >= 3:
                break
            dk = str(extra.get("dataKey") or "")
            if dk in seen:
                continue
            seen.add(dk)
            blocks.append(extra)
    return blocks[:3]


def _ensure_nav_and_secondary_pages(
    defn: Dict[str, Any],
    profile: Dict[str, Any],
    column_defs: List[Dict[str, Any]],
    requirement: str,
) -> Dict[str, Any]:
    """Align pages to prompt screens only — no default Data page / junk nav."""
    out = align_pages_to_prompt_screens(defn, requirement)
    pages = [p for p in (out.get("pages") or []) if isinstance(p, dict)]
    if not pages:
        return out

    def _is_junk_page(p: Dict[str, Any]) -> bool:
        title = str(p.get("title") or "")
        pid = str(p.get("id") or "")
        return bool(
            re.search(r"exact name|^\(|\):$", title, re.I)
            or pid in {"exact_names", "order"}
        )

    # Salvage KPI/table content from junk LLM home pages before dropping them.
    salvage_home = next(
        (
            p
            for p in pages
            if _is_junk_page(p)
            and any(
                isinstance(b, dict) and b.get("type") in ("kpiRow", "dataTable")
                for b in (p.get("blocks") or [])
            )
        ),
        None,
    )

    pages = [p for p in pages if not _is_junk_page(p)]

    prompt_ids = _prompt_screen_ids(requirement)
    explicit = len(prompt_ids) >= 2
    analytics_charts = _analytics_charts_from_prompt(requirement, profile)
    if not analytics_charts and is_support_ticket_profile(profile):
        _, analytics_charts = support_chart_blocks(profile)

    if explicit:
        # Only keep / add pages the prompt named.
        by_id = {str(p.get("id") or ""): p for p in pages}
        by_title = {str(p.get("title") or "").strip().lower(): p for p in pages}
        rebuilt: List[Dict[str, Any]] = []
        for sid in prompt_ids:
            page = by_id.get(sid) or by_title.get(sid.replace("_", " "))
            if page:
                rebuilt.append({**page, "id": sid, "title": page.get("title") or sid.replace("_", " ").title()})
                continue
            if sid == "analytics":
                rebuilt.append(
                    {
                        "id": "analytics",
                        "title": "Analytics",
                        "subtitle": "Trends from uploaded rows",
                        "blocks": list(analytics_charts),
                    }
                )
            elif sid == "predict":
                rebuilt.append(
                    {
                        "id": "predict",
                        "title": "Predict",
                        "subtitle": "What-if scenarios",
                        "blocks": [{"type": "text", "content": "", "hidden": True}],
                    }
                )
            elif sid == "observability":
                rebuilt.append(
                    {
                        "id": "observability",
                        "title": "Observability",
                        "subtitle": "LLM usage",
                        "blocks": [{"type": "text", "content": "", "hidden": True}],
                    }
                )
            elif sid in {"dashboard", "home", "overview"}:
                # Prefer salvaged LLM home (mis-parsed "exact names") then first leftover page.
                home = salvage_home or next(
                    (
                        p
                        for p in pages
                        if str(p.get("id") or "") not in {x.get("id") for x in rebuilt}
                        and str(p.get("id") or "")
                        not in {"analytics", "predict", "observability", "data"}
                    ),
                    None,
                )
                if home:
                    rebuilt.append({**home, "id": "dashboard", "title": "Dashboard"})
                else:
                    rebuilt.append(
                        {
                            "id": "dashboard",
                            "title": "Dashboard",
                            "subtitle": "KPIs and uploaded rows",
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
            elif sid == "data":
                rebuilt.append(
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
                    }
                )
        pages = rebuilt or pages
    else:
        # Legacy: fill Analytics / Predict when missing, but never invent Data.
        if not _has_page(pages, "analytics", "analytic"):
            pages.append(
                {
                    "id": "analytics",
                    "title": "Analytics",
                    "subtitle": "Trends from uploaded rows",
                    "blocks": list(analytics_charts)
                    or _chart_blocks_for_profile(profile, "analytics"),
                }
            )
        if (
            _wants_predict(requirement) or is_support_ticket_profile(profile)
        ) and not _has_page(pages, "predict", "forecast", "what-if"):
            pages.append(
                {
                    "id": "predict",
                    "title": "Predict",
                    "subtitle": "What-if scenarios on numeric columns",
                    "blocks": [{"type": "text", "content": "", "hidden": True}],
                }
            )

    nav = _rebuild_upload_navigation(pages)
    # When prompt listed screens, force nav order to that list.
    if explicit:
        by_id = {str(p.get("id") or ""): p for p in pages}
        nav = []
        for i, sid in enumerate(prompt_ids):
            page = by_id.get(sid)
            if not page:
                continue
            title = str(page.get("title") or sid.replace("_", " ").title())
            nav.append(
                {
                    "label": title if sid != "dashboard" else "Dashboard",
                    "path": "/" if i == 0 else f"/{sid.replace('_', '-')}",
                    "icon": _icon_for_page(sid, title),
                    "pageId": sid,
                }
            )
        pages = [by_id[sid] for sid in prompt_ids if sid in by_id]

    out["pages"] = pages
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
    # Prompt KPIs win exactly — never merge profile defaults on top.
    if prompt_items:
        return prompt_items
    # Only when the prompt named no KPIs at all.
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
    from app_builder.services.kpi_registry import (
        dashboard_kpi_items_from_prompt,
        resolve_dashboard_kpi_data_key,
    )

    prompt_kpis = dashboard_kpi_items_from_prompt(
        prd=prd, requirement=requirement, page_title="Dashboard", page_id="dashboard"
    )
    # Inventory / manufacturing PRDs must never get support-ticket KPI/chart templates.
    inventory_prd = bool(
        re.search(
            r"\b(inventory|warehouse|stockout|sku|reorder|stock qty|aging)\b",
            f"{requirement or ''}\n{prd or ''}",
            re.I,
        )
    )
    if is_support_ticket_profile(profile) and not (inventory_prd and prompt_kpis):
        return _enforce_support_upload_layout(
            defn, profile, column_defs, requirement=requirement, prd=prd
        )

    analytics_charts = _analytics_charts_from_prompt(requirement or "", profile, prd=prd)
    # Never leave Analytics empty: if prompt charts failed to map, use profile charts.
    if not analytics_charts:
        analytics_charts = _chart_blocks_for_profile(profile, "analytics")
    kpi_items = prompt_kpis or _dashboard_kpi_items_for_upload(
        defn, profile, requirement=requirement, prd=prd
    )
    kpi_data_key = "kpis_dashboard"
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
            from app_builder.services.kpi_registry import (
                _canonical_kpi_value_key,
                dedupe_kpi_items_by_value_key,
                is_formula_kpi_label,
                prompt_kpi_cap,
            )

            # Prompt KPIs win. Never append profile/LLM extras beyond what the user asked.
            if kpi_items:
                items = [
                    {
                        "label": str(it.get("label") or ""),
                        "valueKey": _canonical_kpi_value_key(str(it.get("label") or ""))
                        or str(it.get("valueKey") or ""),
                        "color": str(it.get("color") or "primary"),
                    }
                    for it in kpi_items
                    if isinstance(it, dict) and str(it.get("label") or "").strip()
                ]
            else:
                llm_items, _llm_key = _llm_kpi_items(page)
                items = []
                for it in llm_items or []:
                    label = str(it.get("label") or "").strip()
                    if not label or re.search(r"\btrend\b", label, re.I):
                        continue
                    if is_formula_kpi_label(label):
                        # Prefer humanized column header over "Average of col_name".
                        continue
                    items.append(
                        {
                            "label": label,
                            "valueKey": _canonical_kpi_value_key(label)
                            or str(it.get("valueKey") or ""),
                            "color": str(it.get("color") or "primary"),
                        }
                    )
            items = dedupe_kpi_items_by_value_key(
                items,
                cap=prompt_kpi_cap(requirement, prd) or 8,
            )
            # Dashboard overview charts always follow the KPI set (generic manufacturing).
            # Analytics keeps its own Trend charts separately.
            kpi_charts = [
                _bind_upload_chart(b, profile, column_defs, pid or "dashboard", i)
                for i, b in enumerate(_dashboard_charts_from_kpis(items, profile))
            ]
            llm_charts = [
                _bind_upload_chart(b, profile, column_defs, pid or "dashboard", i)
                for i, b in enumerate(page.get("blocks") or [])
                if isinstance(b, dict) and b.get("type") in ("lineChart", "barChart", "pieChart")
            ]
            # Prefer KPI-linked charts; keep LLM charts only when we could not map KPIs.
            if re.search(r"(?is)analytics[^\n]{0,80}?(?:only\s+these\s+\d+\s+)?charts?\b", requirement or ""):
                charts = kpi_charts
            else:
                charts = kpi_charts or llm_charts
            tables = [
                _bind_upload_table(b, column_defs, SOURCE_KEY)
                for b in page.get("blocks") or []
                if isinstance(b, dict) and b.get("type") == "dataTable"
            ]
            new_pages.append(
                {
                    **page,
                    "id": "dashboard" if is_home or pid in ("", "dashboard") else (pid or "dashboard"),
                    "title": "Dashboard" if is_home or "dashboard" in page_title or not page_title else page.get("title"),
                    "blocks": [
                        *([{"type": "kpiRow", "dataKey": kpi_data_key, "items": items}] if items else []),
                        *charts,
                        *(tables or [table_block]),
                    ],
                }
            )
        elif pid == "analytics" or "analytic" in page_title:
            prompt_charts = _analytics_charts_from_prompt(requirement or "", profile, prd=prd)
            # Prompt Analytics charts win; else profile; else any existing chart blocks.
            if prompt_charts:
                blocks = prompt_charts
            elif analytics_charts:
                blocks = list(analytics_charts)
            else:
                blocks = [
                    _bind_upload_chart(b, profile, column_defs, pid or "analytics", i)
                    for i, b in enumerate(page.get("blocks") or [])
                    if isinstance(b, dict)
                    and b.get("type") in ("lineChart", "barChart", "pieChart")
                ]
            new_pages.append(
                {
                    **page,
                    "id": "analytics",
                    "title": "Analytics",
                    "subtitle": "Trends from uploaded rows",
                    "blocks": blocks,
                }
            )
        elif pid == "data":
            tables = [
                _bind_upload_table(b, column_defs, SOURCE_KEY)
                for b in page.get("blocks") or []
                if isinstance(b, dict) and b.get("type") == "dataTable"
            ]
            new_pages.append({**page, "blocks": tables or [table_block]})
        elif pid in ("predict", "observability") or "predict" in page_title or "observ" in page_title:
            # Capability pages — never dump the vendor CSV table here.
            new_pages.append(
                {
                    **page,
                    "blocks": [{"type": "text", "content": "", "hidden": True}],
                }
            )
        elif pid in ("reports",) or "report" in page_title:
            charts = [
                _bind_upload_chart(b, profile, column_defs, pid or "reports", i)
                for i, b in enumerate(page.get("blocks") or [])
                if isinstance(b, dict) and b.get("type") in ("lineChart", "barChart", "pieChart")
            ]
            new_pages.append({**page, "blocks": charts or list(analytics_charts[:2])})
        else:
            kept = []
            for b in page.get("blocks") or []:
                if not isinstance(b, dict):
                    continue
                if b.get("type") in ("kpiRow", "dataTable", "filterBar"):
                    continue
                if b.get("type") in ("lineChart", "barChart", "pieChart"):
                    kept.append(_bind_upload_chart(b, profile, column_defs, pid or "page", len(kept)))
                else:
                    kept.append(b)
            new_pages.append({**page, "blocks": kept or [{"type": "text", "content": "", "hidden": True}]})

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
    # Explicit non-ticket prompt KPIs win entirely (do not pad with ticket templates).
    ticketish = sum(
        1
        for it in prompt_items
        if re.search(r"\bticket|resolution|critical \(open\)|in progress", str(it.get("label") or ""), re.I)
    )
    if prompt_items and ticketish < max(1, len(prompt_items) // 2):
        kpi_items = list(prompt_items)
        dash_charts = [
            b
            for b in (_dashboard_charts_from_kpis(kpi_items, profile) or dash_charts)
        ][:3]
        analytics_charts = _analytics_charts_from_prompt(
            requirement or "", profile, prd=prd
        ) or analytics_charts
    else:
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