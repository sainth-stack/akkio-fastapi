"""KPIs, breakdowns, and volume trends for uploaded IT/service desk tickets."""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

_OPEN_STATUSES = frozenset({
    "open",
    "assigned",
    "in_progress",
    "in progress",
    "pending",
    "new",
    "unassigned",
    "waiting_for_requester",
    "waiting_for_user",
})
_CLOSED_STATUSES = frozenset({"resolved", "closed", "done", "completed"})
_CRITICAL = frozenset({"critical", "urgent", "p1", "sev1", "highest"})


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (s or "").lower()).strip("_")


def _parse_dt(raw: Any) -> Optional[datetime]:
    if raw in (None, ""):
        return None
    if isinstance(raw, datetime):
        return raw
    text = str(raw).strip()
    for fmt in (
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
        "%m/%d/%Y",
        "%m/%d/%Y %H:%M",
    ):
        try:
            return datetime.strptime(text[:19], fmt)
        except ValueError:
            continue
    m = re.match(r"(20\d{2})-(\d{2})-(\d{2})", text)
    if m:
        try:
            return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    return None


def _field_from_profile(profile: Dict[str, Any], role: str, *names: str) -> str:
    cols = [c for c in (profile.get("columns") or []) if isinstance(c, dict)]
    for name in names:
        want = _slug(name)
        for col in cols:
            field = str(col.get("field") or "")
            header = str(col.get("header") or "")
            if _slug(field) == want or _slug(header) == want:
                return field
    for col in cols:
        if col.get("role") == role:
            field = str(col.get("field") or "")
            if names and field and _slug(field) in {_slug(n) for n in names}:
                return field
    for col in cols:
        if col.get("role") == role:
            return str(col.get("field") or "")
    fields_blob = " ".join(str(c.get("field") or "") for c in cols)
    for name in names:
        if name in fields_blob or _slug(name) in fields_blob:
            for col in profile.get("columns") or []:
                if _slug(str(col.get("field") or "")) == _slug(name):
                    return str(col.get("field") or "")
    for name in names:
        for col in profile.get("columns") or []:
            f = str(col.get("field") or "")
            if name.replace("_", "") in f.replace("_", ""):
                return f
    return ""


def support_ticket_kpis(rows: List[Dict[str, Any]], profile: Dict[str, Any]) -> Dict[str, str]:
    status_f = _field_from_profile(profile, "category", "status") or "status"
    priority_f = _field_from_profile(profile, "category", "priority") or "priority"

    total = len(rows)
    open_n = 0
    closed_n = 0
    critical_open = 0
    for r in rows:
        if not isinstance(r, dict):
            continue
        st = str(r.get(status_f) or "").lower().replace(" ", "_")
        pr = str(r.get(priority_f) or "").lower()
        if st in _OPEN_STATUSES:
            open_n += 1
        if st in _CLOSED_STATUSES:
            closed_n += 1
        if pr in _CRITICAL and st not in _CLOSED_STATUSES:
            critical_open += 1

    rate = (100.0 * closed_n / total) if total else 0.0
    return {
        "total_tickets": f"{total:,}",
        "tickets_open": f"{open_n:,}",
        "tickets_closed": f"{closed_n:,}",
        "critical_open_tickets": f"{critical_open:,}",
        "resolution_rate_pct": f"{rate:.1f}%",
    }


def _count_by_field(rows: List[Dict[str, Any]], field: str) -> List[Dict[str, Any]]:
    if not field:
        return []
    groups: Dict[str, int] = defaultdict(int)
    for r in rows:
        if not isinstance(r, dict):
            continue
        label = str(r.get(field) or "").strip() or "Unknown"
        groups[label] += 1
    out = [{field: k, "ticket_count": float(v)} for k, v in sorted(groups.items(), key=lambda x: -x[1])]
    return out[:16]


def _volume_by_week(rows: List[Dict[str, Any]], date_field: str) -> List[Dict[str, Any]]:
    if not date_field:
        return []
    buckets: Dict[str, int] = defaultdict(int)
    for r in rows:
        if not isinstance(r, dict):
            continue
        dt = _parse_dt(r.get(date_field))
        if not dt:
            continue
        iso = dt.isocalendar()
        key = f"{iso[0]}-W{iso[1]:02d}"
        buckets[key] += 1
    keys = sorted(buckets.keys())
    month_names = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
    out: List[Dict[str, Any]] = []
    for key in keys:
        y, w = key.split("-W")
        try:
            label = f"Week {int(w)} {y}"
        except ValueError:
            label = key
        out.append({"period": label, "ticket_count": float(buckets[key])})
    return out


def _volume_by_month(rows: List[Dict[str, Any]], date_field: str) -> List[Dict[str, Any]]:
    if not date_field:
        return []
    buckets: Dict[str, int] = defaultdict(int)
    for r in rows:
        if not isinstance(r, dict):
            continue
        dt = _parse_dt(r.get(date_field))
        if not dt:
            continue
        key = f"{dt.year}-{dt.month:02d}"
        buckets[key] += 1
    month_names = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
    out: List[Dict[str, Any]] = []
    for key in sorted(buckets.keys()):
        y, m = key.split("-")
        label = f"{month_names[int(m) - 1]} {y}"
        out.append({"period": label, "ticket_count": float(buckets[key])})
    return out


def support_chart_blocks(profile: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(dashboard_blocks, analytics_blocks)"""
    status_f = _field_from_profile(profile, "category", "status") or "status"
    priority_f = _field_from_profile(profile, "category", "priority") or "priority"
    category_f = _field_from_profile(profile, "category", "category") or "category"
    agent_f = ""
    for col in profile.get("columns") or []:
        if isinstance(col, dict) and "agent" in str(col.get("field") or "").lower():
            agent_f = str(col.get("field") or "")
            break
    date_f = str(profile.get("dateField") or "") or _field_from_profile(
        profile, "date", "created_at", "opened_at", "reported_at"
    )

    dash: List[Dict[str, Any]] = [
        {
            "type": "pieChart",
            "title": "Tickets by status",
            "dataKey": "chart_dashboard_by_status",
            "categoryKey": status_f,
        },
        {
            "type": "barChart",
            "title": "Tickets by priority",
            "dataKey": "chart_dashboard_by_priority",
            "xAxisKey": priority_f,
            "series": [{"dataKey": "ticket_count", "name": "Tickets"}],
        },
    ]
    analytics: List[Dict[str, Any]] = [
        {
            "type": "lineChart",
            "title": "Ticket volume trend by week",
            "dataKey": "chart_analytics_volume_trend",
            "xAxisKey": "period",
            "series": [{"dataKey": "ticket_count", "name": "Tickets opened"}],
        },
        {
            "type": "barChart",
            "title": "Tickets by category",
            "dataKey": "chart_analytics_by_category",
            "xAxisKey": category_f,
            "series": [{"dataKey": "ticket_count", "name": "Tickets"}],
        },
    ]
    if agent_f:
        analytics.append(
            {
                "type": "barChart",
                "title": "Tickets by assigned agent",
                "dataKey": "chart_analytics_by_agent",
                "xAxisKey": agent_f,
                "series": [{"dataKey": "ticket_count", "name": "Tickets"}],
            }
        )
    if not date_f:
        analytics = [b for b in analytics if b.get("type") != "lineChart"]
    return dash, analytics


def support_kpi_items() -> List[Dict[str, Any]]:
    return [
        {"label": "Total tickets", "valueKey": "total_tickets", "color": "primary"},
        {"label": "Open / in progress", "valueKey": "tickets_open", "color": "warning"},
        {"label": "Resolved / closed", "valueKey": "tickets_closed", "color": "success"},
        {"label": "Critical (open)", "valueKey": "critical_open_tickets", "color": "error"},
        {"label": "Resolution rate", "valueKey": "resolution_rate_pct", "color": "info"},
    ]


def apply_support_derived_data(
    defn: Dict[str, Any],
    rows: List[Dict[str, Any]],
    profile: Dict[str, Any],
) -> Dict[str, Any]:
    """Fill KPI and chart bags for support_tickets blueprint."""
    if not rows:
        return defn
    from app_builder.services.kpi_registry import resolve_dashboard_kpi_data_key, sync_kpi_bundle_alias

    out = dict(defn)
    bag = dict(out.get("data") or {})
    kpi_bundle = support_ticket_kpis(rows, profile)
    bundle_key = resolve_dashboard_kpi_data_key(out)
    bag[bundle_key] = kpi_bundle
    sync_kpi_bundle_alias(bag, bundle_key)

    status_f = _field_from_profile(profile, "category", "status") or "status"
    priority_f = _field_from_profile(profile, "category", "priority") or "priority"
    category_f = _field_from_profile(profile, "category", "category") or "category"
    agent_f = ""
    for col in profile.get("columns") or []:
        if isinstance(col, dict) and "agent" in str(col.get("field") or "").lower():
            agent_f = str(col.get("field") or "")
    date_f = _field_from_profile(profile, "date", "created_at", "opened_at")

    bag["chart_dashboard_by_status"] = _pie_slices(_count_by_field(rows, status_f))
    bag["chart_dashboard_by_priority"] = _count_by_field(rows, priority_f)

    trend = _volume_by_week(rows, date_f)
    if len(trend) < 2:
        trend = _volume_by_month(rows, date_f)
    bag["chart_analytics_volume_trend"] = trend
    bag["chart_analytics_by_category"] = _count_by_field(rows, category_f)
    if agent_f:
        bag["chart_analytics_by_agent"] = _count_by_field(rows, agent_f)

    for page in out.get("pages") or []:
        if not isinstance(page, dict):
            continue
        for block in page.get("blocks") or []:
            if not isinstance(block, dict):
                continue
            dk = str(block.get("dataKey") or "")
            if dk == "kpis_dashboard":
                continue
            if block.get("type") == "dataTable":
                from app_builder.services.prompt_source_upload import SOURCE_KEY

                bag[dk] = rows
            elif dk in bag:
                continue
            elif block.get("type") in ("lineChart", "barChart", "pieChart") and dk:
                suffix = dk
                for prefix in ("chart_reports_", "chart_dashboard_", "chart_analytics_", "chart_data_"):
                    if dk.startswith(prefix):
                        suffix = dk[len(prefix):]
                        break
                for candidate in (
                    f"chart_analytics_{suffix}",
                    f"chart_dashboard_{suffix}",
                    dk.replace("chart_reports_", "chart_analytics_"),
                ):
                    if candidate in bag and isinstance(bag.get(candidate), list):
                        bag[dk] = list(bag[candidate])
                        break
    out["data"] = bag
    return out


def _pie_slices(count_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in count_rows:
        if not isinstance(row, dict):
            continue
        name = next((str(v) for k, v in row.items() if k != "ticket_count"), "Unknown")
        val = row.get("ticket_count") or 0
        out.append({"name": name[:40], "value": float(val)})
    return out


def is_support_ticket_profile(profile: Dict[str, Any]) -> bool:
    return str(profile.get("blueprint") or "") == "support_tickets" or str(profile.get("domain") or "") == "support"