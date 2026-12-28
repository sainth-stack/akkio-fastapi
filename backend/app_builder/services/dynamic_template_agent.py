"""Dynamic template agent for the Others domain.

Manufacturing and retail keep their existing builders. When the user selects Others,
this agent turns any request — timesheet, expenses, travel, resume review, or another
app — into a page template, sample records, and assistant rules.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger("app_builder")

TEMPLATE_AGENT = "dynamic_template_agent"

_SYSTEM = """You design an application template from the user's request.
Return JSON only:
{
  "appName": "short name",
  "kind": "workflow" or "review",
  "summary": "one sentence",
  "pages": [
    {
      "id": "dashboard",
      "title": "Dashboard",
      "purpose": "what this page is for",
      "kpis": ["KPI name"],
      "columns": ["column_name"],
      "charts": ["Bar chart: title"]
    }
  ],
  "columns": ["column_name"],
  "rows": [{"column_name": "value"}],
  "assistantInstructions": "rules the in-app assistant must follow, or empty"
}
Rules:
- Build the app the user asked for. Do not turn it into a manufacturing, inventory, or retail store app.
- Use 2 to 6 pages named from the request.
- columns are snake_case and match the records on the main table.
- rows: 8 to 12 realistic sample records. Do not invent a real person's private history.
- For a resume or document review app, kind is review, keep every rule the user wrote in assistantInstructions, and do not invent experience, skills, companies, degrees, or achievements.
- No markdown."""


def is_others_domain(domain: str = "") -> bool:
    return (domain or "").strip().lower() in {"others", "other", "general"}


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    return slug or "page"


def _rows(columns: List[str], samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{col: row.get(col, "") for col in columns} for row in samples]


def _workflow(
    app_name: str,
    summary: str,
    pages: List[Dict[str, Any]],
    columns: List[str],
    samples: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "appName": app_name,
        "kind": "workflow",
        "summary": summary,
        "pages": pages,
        "columns": columns,
        "rows": _rows(columns, samples),
        "assistantInstructions": "",
        "generated": True,
    }


def _timesheet() -> Dict[str, Any]:
    columns = ["entry_id", "employee", "project", "work_date", "hours", "billable", "status"]
    samples = [
        {"entry_id": "TS-1001", "employee": "Asha Rao", "project": "Website refresh", "work_date": "2026-12-01", "hours": 7.5, "billable": "Yes", "status": "Approved"},
        {"entry_id": "TS-1002", "employee": "Asha Rao", "project": "Website refresh", "work_date": "2026-12-02", "hours": 8, "billable": "Yes", "status": "Approved"},
        {"entry_id": "TS-1003", "employee": "Vikram Shah", "project": "Payroll rollout", "work_date": "2026-12-01", "hours": 6, "billable": "Yes", "status": "Submitted"},
        {"entry_id": "TS-1004", "employee": "Vikram Shah", "project": "Payroll rollout", "work_date": "2026-12-03", "hours": 4.5, "billable": "No", "status": "Submitted"},
        {"entry_id": "TS-1005", "employee": "Meera Iyer", "project": "Support desk", "work_date": "2026-12-02", "hours": 8, "billable": "Yes", "status": "Approved"},
        {"entry_id": "TS-1006", "employee": "Meera Iyer", "project": "Support desk", "work_date": "2026-12-04", "hours": 3, "billable": "No", "status": "Draft"},
        {"entry_id": "TS-1007", "employee": "Rohan Das", "project": "Website refresh", "work_date": "2026-12-03", "hours": 7, "billable": "Yes", "status": "Rejected"},
        {"entry_id": "TS-1008", "employee": "Rohan Das", "project": "Internal training", "work_date": "2026-12-05", "hours": 5, "billable": "No", "status": "Draft"},
    ]
    pages = [
        {"id": "dashboard", "title": "Dashboard", "purpose": "Hours, approvals, and billable time", "kpis": ["Total hours", "Billable hours", "Pending approvals", "Rejected entries"], "columns": columns, "charts": ["Bar chart: Hours by project", "Donut chart: Entries by status"]},
        {"id": "timesheets", "title": "Timesheets", "purpose": "Review each time entry", "kpis": [], "columns": columns, "charts": []},
        {"id": "approvals", "title": "Approvals", "purpose": "Submitted entries waiting for a decision", "kpis": [], "columns": columns, "charts": []},
        {"id": "reports", "title": "Reports", "purpose": "Hours by employee and project", "kpis": [], "columns": columns, "charts": ["Bar chart: Hours by employee"]},
    ]
    return _workflow("Timesheets", "Track hours, projects, and timesheet approvals.", pages, columns, samples)


def _expense() -> Dict[str, Any]:
    columns = ["expense_id", "employee", "category", "amount", "expense_date", "status", "notes"]
    samples = [
        {"expense_id": "EX-201", "employee": "Asha Rao", "category": "Travel", "amount": 4200, "expense_date": "2026-12-02", "status": "Approved", "notes": "Client visit cab"},
        {"expense_id": "EX-202", "employee": "Vikram Shah", "category": "Meals", "amount": 860, "expense_date": "2026-12-03", "status": "Submitted", "notes": "Team lunch"},
        {"expense_id": "EX-203", "employee": "Meera Iyer", "category": "Software", "amount": 2400, "expense_date": "2026-12-04", "status": "Approved", "notes": "Design tool"},
        {"expense_id": "EX-204", "employee": "Rohan Das", "category": "Travel", "amount": 6100, "expense_date": "2026-12-05", "status": "Submitted", "notes": "Train ticket"},
        {"expense_id": "EX-205", "employee": "Asha Rao", "category": "Office", "amount": 540, "expense_date": "2026-12-06", "status": "Rejected", "notes": "Missing receipt"},
        {"expense_id": "EX-206", "employee": "Meera Iyer", "category": "Meals", "amount": 390, "expense_date": "2026-12-07", "status": "Approved", "notes": "Client dinner"},
        {"expense_id": "EX-207", "employee": "Vikram Shah", "category": "Travel", "amount": 1800, "expense_date": "2026-12-08", "status": "Draft", "notes": "Airport transfer"},
        {"expense_id": "EX-208", "employee": "Rohan Das", "category": "Software", "amount": 999, "expense_date": "2026-12-09", "status": "Submitted", "notes": "Plugin license"},
    ]
    pages = [
        {"id": "dashboard", "title": "Dashboard", "purpose": "Spend, pending claims, and categories", "kpis": ["Total expenses", "Pending amount", "Approved amount", "Rejected claims"], "columns": columns, "charts": ["Bar chart: Spend by category", "Donut chart: Claims by status"]},
        {"id": "expenses", "title": "Expenses", "purpose": "Every expense claim", "kpis": [], "columns": columns, "charts": []},
        {"id": "approvals", "title": "Approvals", "purpose": "Claims waiting for approval", "kpis": [], "columns": columns, "charts": []},
        {"id": "reports", "title": "Reports", "purpose": "Spend by employee and category", "kpis": [], "columns": columns, "charts": ["Bar chart: Spend by employee"]},
    ]
    return _workflow("Expenses", "Submit, approve, and report employee expenses.", pages, columns, samples)


def _travel() -> Dict[str, Any]:
    columns = ["trip_id", "traveler", "destination", "start_date", "end_date", "purpose", "estimated_cost", "status"]
    samples = [
        {"trip_id": "TR-11", "traveler": "Asha Rao", "destination": "Bengaluru", "start_date": "2026-12-10", "end_date": "2026-12-12", "purpose": "Client workshop", "estimated_cost": 28000, "status": "Approved"},
        {"trip_id": "TR-12", "traveler": "Vikram Shah", "destination": "Pune", "start_date": "2026-12-14", "end_date": "2026-12-15", "purpose": "Vendor review", "estimated_cost": 16000, "status": "Submitted"},
        {"trip_id": "TR-13", "traveler": "Meera Iyer", "destination": "Delhi", "start_date": "2026-12-16", "end_date": "2026-12-18", "purpose": "Conference", "estimated_cost": 34000, "status": "Approved"},
        {"trip_id": "TR-14", "traveler": "Rohan Das", "destination": "Hyderabad", "start_date": "2026-12-18", "end_date": "2026-12-19", "purpose": "Site visit", "estimated_cost": 14500, "status": "Draft"},
        {"trip_id": "TR-15", "traveler": "Asha Rao", "destination": "Mumbai", "start_date": "2026-12-21", "end_date": "2026-12-22", "purpose": "Quarterly review", "estimated_cost": 22000, "status": "Submitted"},
        {"trip_id": "TR-16", "traveler": "Meera Iyer", "destination": "Chennai", "start_date": "2026-12-08", "end_date": "2026-12-09", "purpose": "Training", "estimated_cost": 12000, "status": "Rejected"},
        {"trip_id": "TR-17", "traveler": "Vikram Shah", "destination": "Kochi", "start_date": "2026-12-28", "end_date": "2026-12-30", "purpose": "Partner meeting", "estimated_cost": 26000, "status": "Approved"},
        {"trip_id": "TR-18", "traveler": "Rohan Das", "destination": "Jaipur", "start_date": "2027-01-04", "end_date": "2027-01-06", "purpose": "Audit", "estimated_cost": 19000, "status": "Submitted"},
    ]
    pages = [
        {"id": "dashboard", "title": "Dashboard", "purpose": "Upcoming trips, cost, and approvals", "kpis": ["Open trips", "Pending approvals", "Estimated travel cost", "Approved trips"], "columns": columns, "charts": ["Bar chart: Travel cost by destination", "Donut chart: Trips by status"]},
        {"id": "trips", "title": "Trips", "purpose": "Travel requests and itineraries", "kpis": [], "columns": columns, "charts": []},
        {"id": "approvals", "title": "Approvals", "purpose": "Trips waiting for approval", "kpis": [], "columns": columns, "charts": []},
        {"id": "reports", "title": "Reports", "purpose": "Travel cost by traveler and destination", "kpis": [], "columns": columns, "charts": ["Bar chart: Cost by traveler"]},
    ]
    return _workflow("Travel", "Request, approve, and track business travel.", pages, columns, samples)


_REVIEW_LABELS = ("resume", "cover letter", "contract", "proposal", "essay")


def is_review_request(requirement: str) -> bool:
    """True when the app reviews a document the end user brings, so it needs no sample dataset."""
    return fallback_template(requirement).get("kind") == "review"


def _review_label(template: Dict[str, Any]) -> str:
    title = f"{template.get('appName') or ''} {template.get('summary') or ''}".lower()
    if re.search(r"\bcv\b|curriculum vitae", title):
        return "resume"
    return next((label for label in _REVIEW_LABELS if label in title), "document")


def _rule_lines(rules: str) -> List[str]:
    """One entry per rule, without headings, bullets, or the page list."""
    lines = []
    for line in (rules or "").splitlines():
        text = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip()
        if text and not text.endswith(":") and not re.match(r"pages?\s*:|you are an? ", text, re.I):
            lines.append(text)
    return lines


def _review_pages(template: Dict[str, Any], label: str) -> List[Dict[str, Any]]:
    return [
        {"id": "review", "title": "Review", "purpose": f"Upload a {label} and get feedback"},
        {"id": "saved_reviews", "title": "Saved reviews", "purpose": "Reviews saved in this browser"},
        {"id": "rules", "title": "Review rules", "purpose": "The rules the reviewer follows"},
    ]


def _resume_rules(requirement: str) -> str:
    text = (requirement or "").strip()
    # A pasted prompt can stop partway through this closing line.
    text = re.sub(
        r"(This is career coaching) feed\w*$",
        r"\1 feedback, not a hiring decision.",
        text,
    )
    if re.search(r"do not invent|only use information present|career coach|resume", text, re.I) and len(text) > 80:
        return text
    return (
        "Analyze the resume and provide practical, honest, and helpful feedback.\n"
        "Do not invent experience, skills, companies, degrees, or achievements.\n"
        "Only use information present in the resume.\n"
        "If something is missing, say it is missing.\n"
        "Keep the feedback professional and constructive.\n"
        "Focus on improving the resume, not judging the person.\n"
        "This is career coaching feedback, not a hiring decision."
    )


def _resume(requirement: str) -> Dict[str, Any]:
    rules = _resume_rules(requirement)
    return {
        "appName": "Resume Review",
        "kind": "review",
        "summary": "Review a resume and give career-coaching feedback using only what the resume contains.",
        "pages": [
            {"id": "review", "title": "Review", "purpose": "Upload a resume and get feedback", "kpis": [], "columns": [], "charts": []},
            {"id": "saved_reviews", "title": "Saved reviews", "purpose": "Reviews saved in this browser", "kpis": [], "columns": [], "charts": []},
            {"id": "rules", "title": "Review rules", "purpose": "The rules the reviewer follows", "kpis": [], "columns": [], "charts": []},
        ],
        "columns": [],
        "rows": [],
        "assistantInstructions": rules,
        "generated": True,
    }


def _document_review(requirement: str, label: str) -> Dict[str, Any]:
    return {
        "appName": f"{label.title()} Review",
        "kind": "review",
        "summary": f"Review a {label} and give feedback using only what the {label} contains.",
        "pages": _review_pages({}, label),
        "columns": [],
        "rows": [],
        "assistantInstructions": (requirement or "").strip()[:8000],
        "generated": True,
    }


def _generic(requirement: str) -> Dict[str, Any]:
    title = "Workspace"
    words = re.findall(r"[A-Za-z][A-Za-z0-9]+", requirement or "")
    skip = {"build", "create", "make", "app", "application", "with", "from", "that", "this", "want", "need"}
    named = [w for w in words if w.lower() not in skip]
    if named:
        title = " ".join(named[:3]).title()
    columns = ["record_id", "name", "category", "owner", "status", "updated_on"]
    samples = [
        {"record_id": f"REC-{i+1:03d}", "name": f"{title} item {i+1}", "category": ("Open", "Review", "Done")[i % 3], "owner": ("Asha", "Vikram", "Meera", "Rohan")[i % 4], "status": ("Open", "In progress", "Done")[i % 3], "updated_on": f"2026-12-{i+1:02d}"}
        for i in range(8)
    ]
    pages = [
        {"id": "dashboard", "title": "Dashboard", "purpose": f"Overview of {title}", "kpis": ["Total records", "Open items", "In progress", "Done"], "columns": columns, "charts": ["Bar chart: Records by category", "Donut chart: Records by status"]},
        {"id": "records", "title": "Records", "purpose": "Every record in this app", "kpis": [], "columns": columns, "charts": []},
        {"id": "reports", "title": "Reports", "purpose": "Status and owner summary", "kpis": [], "columns": columns, "charts": ["Bar chart: Records by owner"]},
    ]
    return _workflow(title, f"A working app for: {(requirement or title).strip()[:180]}", pages, columns, samples)


def fallback_template(requirement: str) -> Dict[str, Any]:
    text = (requirement or "").lower()
    if re.search(r"resume|cv\b|curriculum vitae", text):
        return _resume(requirement)
    if re.search(r"time\s*sheet|timesheet|time tracking|work hours", text):
        return _timesheet()
    if re.search(r"\bexpense|\bclaim\b|reimburse", text):
        return _expense()
    if re.search(r"\btravel\b|\btrip\b|itinerary", text):
        return _travel()
    reviewed = re.search(r"\b(cover letter|contract|proposal|essay)s?\b", text)
    if reviewed and re.search(r"\breview(?:s|er|ing)?\b|\bfeedback\b|\banaly[sz]e", text):
        return _document_review(requirement, reviewed.group(1))
    return _generic(requirement)


def _parse_template(text: str) -> Optional[Dict[str, Any]]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        try:
            from json_repair import repair_json

            data = json.loads(repair_json(raw))
        except Exception:
            return None
    if not isinstance(data, dict) or not isinstance(data.get("pages"), list) or len(data["pages"]) < 1:
        return None
    pages = []
    for page in data["pages"][:6]:
        if not isinstance(page, dict):
            continue
        title = str(page.get("title") or page.get("id") or "").strip()
        if not title:
            continue
        pages.append({
            "id": _slug(str(page.get("id") or title)),
            "title": title,
            "purpose": str(page.get("purpose") or title),
            "kpis": [str(k) for k in (page.get("kpis") or []) if str(k).strip()][:6],
            "columns": [str(c) for c in (page.get("columns") or []) if str(c).strip()][:10],
            "charts": [str(c) for c in (page.get("charts") or []) if str(c).strip()][:4],
        })
    if not pages:
        return None
    columns = [str(c) for c in (data.get("columns") or pages[0].get("columns") or []) if str(c).strip()][:10]
    rows = []
    for row in data.get("rows") or []:
        if isinstance(row, dict) and columns:
            rows.append({col: row.get(col, "") for col in columns})
    kind = "review" if str(data.get("kind") or "").lower() == "review" else "workflow"
    if kind == "workflow" and (len(columns) < 2 or len(rows) < 4):
        return None
    return {
        "appName": str(data.get("appName") or pages[0]["title"])[:80],
        "kind": kind,
        "summary": str(data.get("summary") or "")[:400],
        "pages": pages,
        "columns": columns,
        "rows": rows[:16],
        "assistantInstructions": str(data.get("assistantInstructions") or "")[:8000],
        "generated": True,
    }


async def build_dynamic_template(
    requirement: str,
    *,
    llm: Any = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
    fallback = fallback_template(requirement)
    # Known apps keep a stable template so a timesheet never becomes a factory dashboard.
    if fallback["appName"] in {"Timesheets", "Expenses", "Travel", "Resume Review"}:
        if fallback["kind"] == "review":
            fallback["assistantInstructions"] = _resume_rules(requirement)
        return fallback
    if use_llm and llm is not None:
        try:
            from langchain_core.messages import HumanMessage, SystemMessage

            response = await llm.ainvoke([
                SystemMessage(content=_SYSTEM),
                HumanMessage(content=f"User request:\n{(requirement or '').strip()[:8000]}"),
            ])
            content = getattr(response, "content", response)
            parsed = _parse_template(content if isinstance(content, str) else str(content))
            if parsed:
                return parsed
        except Exception as exc:
            logger.warning("[dynamic template] model failed: %s", exc)
    return fallback


def template_prd_brief(template: Dict[str, Any]) -> str:
    lines = [
        "Dynamic template for this Others app. Follow these pages and rules. Do not switch to manufacturing or retail.",
        f"App name: {template.get('appName')}",
        f"Kind: {template.get('kind')}",
        f"Summary: {template.get('summary')}",
        "Pages:",
    ]
    for page in template.get("pages") or []:
        lines.append(f"- {page.get('title')}: {page.get('purpose')}")
        if page.get("kpis"):
            lines.append("  KPIs: " + ", ".join(page["kpis"]))
        if page.get("columns"):
            lines.append("  Columns: " + ", ".join(page["columns"]))
    if template.get("assistantInstructions"):
        lines.append("Assistant rules (keep these exactly):")
        lines.append(str(template["assistantInstructions"]))
    return "\n".join(lines)


def apply_dynamic_template(defn: Dict[str, Any], template: Dict[str, Any], requirement: str = "") -> Dict[str, Any]:
    """Replace screens and sample data with the Others template. Theme is kept."""
    is_review = template.get("kind") == "review"
    review_label = _review_label(template) if is_review else ""
    if is_review:
        # Review apps work on the document the end user brings: no tables and no sample records.
        template = {**template, "pages": _review_pages(template, review_label), "columns": [], "rows": []}
    out = dict(defn)
    meta = dict(out.get("meta") or {})
    meta["appName"] = template.get("appName") or meta.get("appName") or "Workspace"
    meta["domain"] = "others"
    meta["description"] = template.get("summary") or meta.get("description") or ""
    meta["requirement"] = requirement or meta.get("requirement") or ""
    meta["assistantInstructions"] = template.get("assistantInstructions") or ""
    # Others apps are ordinary business screens. Manufacturing extras stay off:
    # no KPI agent pages, no predict, and no RAG export chrome.
    caps = [
        c for c in (meta.get("capabilities") or [])
        if c not in {"predict", "kpi_agents", "rag_export", "llm_observability"}
    ]
    if "rag_chat" not in caps:
        caps.append("rag_chat")
    if is_review:
        caps = [c for c in caps if c != "local_records"] + ([] if "document_review" in caps else ["document_review"])
    elif "local_records" not in caps:
        caps.append("local_records")
    meta["capabilities"] = caps
    meta.pop("agents", None)
    columns = [str(c) for c in (template.get("columns") or []) if str(c).strip()]
    rows = template.get("rows") if isinstance(template.get("rows"), list) else []
    column_defs = [{"field": col, "header": col.replace("_", " ").title()} for col in columns]
    data_key = "others_records"
    bag = {data_key: rows} if rows else {}
    pages = []
    navigation = []
    for index, page in enumerate(template.get("pages") or []):
        pid = _slug(str(page.get("id") or page.get("title") or f"page_{index+1}"))
        blocks: List[Dict[str, Any]] = []
        if page.get("purpose"):
            blocks.append({"type": "text", "content": str(page["purpose"])})
        if is_review and template.get("assistantInstructions") and pid == "rules":
            blocks.append({"type": "text", "content": str(template["assistantInstructions"])})
        kpis = page.get("kpis") or []
        if kpis and rows:
            items = []
            kpi_values = {}
            for kpi_i, label in enumerate(kpis):
                key = f"kpi_{kpi_i+1}"
                items.append({"label": label, "valueKey": key, "color": "primary"})
                kpi_values[key] = _kpi_value(label, rows)
            bag[f"kpis_{pid}"] = kpi_values
            blocks.append({"type": "kpiRow", "items": items})
        for chart_i, chart in enumerate(page.get("charts") or []):
            if not rows or not columns:
                continue
            chart_key = f"chart_{pid}_{chart_i+1}"
            bag[chart_key] = _chart_rows(chart, rows, columns)
            chart_type = "pieChart" if str(chart).lower().startswith("donut") else "barChart"
            blocks.append({
                "type": chart_type,
                "title": re.sub(r"^(Bar|Donut|Line) chart:\s*", "", str(chart), flags=re.I),
                "dataKey": chart_key,
                "xAxisKey": "name",
                "series": [{"dataKey": "value", "name": "Value"}],
                "height": 280,
            })
        page_columns = page.get("columns") or columns
        page_rows = rows
        page_key = data_key
        if pid == "approvals":
            page_rows = [
                row for row in rows
                if str(row.get("status") or "").lower() in {"submitted", "pending", "draft"}
            ]
            page_key = "others_approvals"
            bag[page_key] = page_rows
        if page_columns and template.get("kind") != "review" and (page_rows or pid == "approvals" or rows):
            blocks.append({
                "type": "dataTable",
                "title": page.get("title") or "Records",
                "dataKey": page_key,
                "searchable": True,
                "columns": [{"field": col, "header": col.replace("_", " ").title()} for col in page_columns],
            })
        if not blocks:
            blocks.append({"type": "text", "content": page.get("title") or "Page"})
        pages.append({"id": pid, "title": page.get("title") or pid, "subtitle": page.get("purpose") or "", "blocks": blocks})
        navigation.append({
            "label": page.get("title") or pid,
            "path": "/" if index == 0 else f"/{pid}",
            "icon": "Dashboard" if index == 0 else "Article",
            "pageId": pid,
        })
    if template.get("kind") != "review" and columns:
        create_pages = [
            _slug(str(page.get("id") or page.get("title") or ""))
            for page in (template.get("pages") or [])
            if _slug(str(page.get("id") or page.get("title") or "")) not in {"dashboard", "approvals", "reports", "review", "rules"}
        ]
        meta["recordModel"] = {
            "dataKey": data_key,
            "approvalsKey": "others_approvals",
            "idField": columns[0],
            "statusField": "status" if "status" in columns else "",
            "columns": columns,
            "createPageIds": create_pages or ["dashboard"],
            "createLabel": f"New {str(template.get('appName') or 'record').rstrip('s').lower()}",
            "seed": f"{template.get('appName') or 'app'}:{len(rows)}:{rows[0].get(columns[0], '') if rows else ''}",
            "pages": [
                {
                    "id": _slug(str(page.get("id") or page.get("title") or "")),
                    "kpis": page.get("kpis") or [],
                    "charts": page.get("charts") or [],
                }
                for page in (template.get("pages") or [])
            ],
        }
    if is_review:
        meta["reviewModel"] = {
            "reviewPageId": "review",
            "savedPageId": "saved_reviews",
            "rulesPageId": "rules",
            "documentLabel": review_label,
            "jobMatch": review_label in {"resume", "cover letter"},
            "rules": _rule_lines(str(template.get("assistantInstructions") or "")),
        }
    if template.get("assistantInstructions"):
        rules = str(template["assistantInstructions"])
        meta["ragDocuments"] = [{
            "filename": "assistant-rules.txt",
            "text": rules,
            "chunks": [rules],
            "generated": True,
        }]
        meta["ragSource"] = "generated"
    out["meta"] = meta
    out["pages"] = pages
    out["navigation"] = navigation
    out["data"] = bag
    out["mock"] = dict(bag)
    return out


def attach_others_knowledge(defn: Dict[str, Any], upload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Keep the policy for the in-app assistant. Do not add a records-table Policy page."""
    if not isinstance(upload, dict) or not str(upload.get("text") or "").strip():
        return defn
    if upload.get("generated") and (defn.get("meta") or {}).get("reviewModel"):
        # A review app follows the user's rules, not a generated policy.
        return defn
    from app_builder.services.prompt_rag_upload import rag_documents_from_upload

    out = dict(defn)
    meta = dict(out.get("meta") or {})
    meta["ragDocuments"] = rag_documents_from_upload(upload)
    meta["ragSource"] = "generated" if upload.get("generated") else "upload"
    out["meta"] = meta
    return out


def apply_others_user_rows(
    defn: Dict[str, Any],
    template: Dict[str, Any],
    upload: Dict[str, Any],
    requirement: str = "",
) -> Dict[str, Any]:
    """Use a file the user uploaded. A generated sample dataset does not replace the app template."""
    if not isinstance(upload, dict) or upload.get("generated") or not upload.get("rows"):
        return defn
    columns = [str(c).strip() for c in (upload.get("columns") or []) if str(c).strip()]
    rows = [row for row in (upload.get("rows") or []) if isinstance(row, dict)]
    if len(columns) < 2 or len(rows) < 1:
        return defn
    updated = dict(template)
    updated["columns"] = columns
    updated["rows"] = [{col: row.get(col, "") for col in columns} for row in rows]
    pages = []
    for page in template.get("pages") or []:
        if not isinstance(page, dict):
            continue
        page_copy = dict(page)
        page_copy["columns"] = columns
        pages.append(page_copy)
    updated["pages"] = pages
    return apply_dynamic_template(defn, updated, requirement)


def _kpi_value(label: str, rows: List[Dict[str, Any]]) -> Any:
    low = label.lower()
    if "pending" in low or "submitted" in low:
        return sum(1 for row in rows if str(row.get("status") or "").lower() in {"submitted", "draft", "pending"})
    if "reject" in low:
        return sum(1 for row in rows if "reject" in str(row.get("status") or "").lower())
    if "approv" in low:
        return sum(1 for row in rows if "approv" in str(row.get("status") or "").lower())
    if "hour" in low:
        total = 0.0
        for row in rows:
            try:
                hours = float(row.get("hours") or row.get("hours_worked") or 0)
            except (TypeError, ValueError):
                hours = 0
            billable = str(row.get("billable") or "").lower()
            if "billable" in low and billable not in {"yes", "true", "1"} and not row.get("billable_hours"):
                continue
            if "billable" in low and row.get("billable_hours") not in (None, ""):
                try:
                    hours = float(row.get("billable_hours") or 0)
                except (TypeError, ValueError):
                    hours = 0
            total += hours
        return round(total, 1)
    if "cost" in low or "amount" in low or "expense" in low or "spend" in low:
        field = "amount" if any("amount" in row for row in rows) else "estimated_cost"
        total = 0.0
        for row in rows:
            try:
                total += float(row.get(field) or 0)
            except (TypeError, ValueError):
                pass
        return round(total, 2)
    if "open" in low:
        return sum(1 for row in rows if str(row.get("status") or "").lower() in {"open", "draft", "submitted", "in progress"})
    return len(rows)


def _chart_rows(chart: str, rows: List[Dict[str, Any]], columns: List[str]) -> List[Dict[str, Any]]:
    low = chart.lower()
    group = "status" if "status" in columns else columns[1]
    for candidate in ("project", "category", "destination", "employee", "traveler", "owner", "status"):
        if candidate in low and candidate in columns:
            group = candidate
            break
    value_field = "hours" if "hours" in columns else "amount" if "amount" in columns else "estimated_cost" if "estimated_cost" in columns else ""
    totals: Dict[str, float] = {}
    for row in rows:
        name = str(row.get(group) or "Other")
        if value_field:
            try:
                totals[name] = totals.get(name, 0) + float(row.get(value_field) or 0)
            except (TypeError, ValueError):
                totals[name] = totals.get(name, 0) + 1
        else:
            totals[name] = totals.get(name, 0) + 1
    return [{"name": name, "value": round(value, 2)} for name, value in totals.items()]
