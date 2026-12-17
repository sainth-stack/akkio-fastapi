"""Dynamic per-KPI AI agents.

One agent per Dashboard KPI. Each agent owns a screen ("<KPI> Overview") with three KPI
cards, a bar chart by category, a donut by a second dimension and (when the data has a
time field) a trend line. Everything is derived from the final AppDefinition, so it works
for any prompt, any KPI count and any uploaded data — with or without an LLM.

Public API
----------
- ``derive_agent_specs``  : KPI → ordered ``AgentSpec`` dicts (names, ids, badges).
- ``parse_prd_agents``    : read the PRD "AI Agents" section (optional naming override).
- ``strip_kpi_agents``    : remove previously generated agent pages/nav/data (idempotency).
- ``build_agent_artifacts``: compute one agent's page + data in staged, reportable steps.
- ``apply_kpi_agents``    : sync, idempotent pipeline step used everywhere.
- ``run_kpi_agents_phase``: async parallel variant that streams per-agent progress.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
from collections import defaultdict
from datetime import datetime
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("app_builder")

AGENT_GROUP = "AI Agents"
AGENT_PAGE_PREFIX = "agent_"
AGENT_EVENT_PREFIX = "kpi_agent_"
AGENT_EVENT_GROUP = "kpi_agents"
MAX_AGENTS = 6
MAX_ROWS = 20000
CAPABILITY = "kpi_agents"

EmitFn = Callable[[Dict[str, Any]], Awaitable[None]]

# Small pacing so the UI shows each agent's stages live (all agents run concurrently, so total
# added latency is ~stages × delay, not × agents). Set KPI_AGENT_STAGE_DELAY=0 to disable.
def _stage_delay() -> float:
    try:
        return float(os.environ.get("KPI_AGENT_STAGE_DELAY", "0.45"))
    except ValueError:
        return 0.45


async def _beat(extra: float = 0.0) -> None:
    delay = _stage_delay()
    if delay > 0:
        await asyncio.sleep(delay + extra)

# Stage → cumulative percent when that stage completes (single source for UI + backend).
STAGE_PCT: Dict[str, int] = {
    "spec": 10,
    "bind": 25,
    "cards": 45,
    "charts": 70,
    "assemble": 80,
    "code": 90,
    "route": 96,
    "verify": 100,
}

_LEAD_WORDS = re.compile(
    r"^(?:(?:total|average|avg|mean|overall|current|net|gross|number of|count of|no\.? of|percentage of|pct of|%\s*of|"
    r"active|avg\.)\s+)+",
    re.I,
)
_STOP_WORDS = {"of", "the", "a", "an", "in", "per", "by", "for", "and"}
_RISK_TAIL = re.compile(r"\b(incidents?|events?|occurrences?|breaches|failures?)$", re.I)
_RATE_FIELD = re.compile(
    r"pct|percent|rate|ratio|aging|age|days|avg|average|score|rating|yield|price|cost_per|unit_|lead_time|mttr|mtbf|"
    r"turnover|margin|oee|temperature",
    re.I,
)
_TIME_NAME = re.compile(r"month|period|week|quarter|year|date|_at$|timestamp|day$", re.I)
_ID_NAME = re.compile(r"(^|_)id$|_no$|_number$|^sku$|^tag$|uuid|code$", re.I)


# --------------------------------------------------------------------------- helpers
def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")[:40] or "kpi"


def _num(val: Any) -> Optional[float]:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        s = val.strip().replace(",", "").replace("₹", "").replace("$", "").replace("%", "")
        if re.fullmatch(r"-?\d+(\.\d+)?", s):
            try:
                return float(s)
            except ValueError:
                return None
    return None


_UNIT_TAIL = re.compile(r"\s+(inr|usd|eur|gbp|aed)$", re.I)


def _humanize(field: str) -> str:
    text = re.sub(r"\s+", " ", re.sub(r"[_\-]+", " ", field or "")).strip().title()
    return _UNIT_TAIL.sub("", text) or text


def _fmt_money(n: float, prefix: str) -> str:
    a = abs(n)
    if prefix == "₹":
        if a >= 10_000_000:
            return f"₹{n / 10_000_000:.2f}Cr"
        if a >= 100_000:
            return f"₹{n / 100_000:.2f}L"
        return f"₹{n:,.0f}"
    if a >= 1_000_000_000:
        return f"{prefix}{n / 1_000_000_000:.2f}B"
    if a >= 1_000_000:
        return f"{prefix}{n / 1_000_000:.2f}M"
    if a >= 1_000:
        return f"{prefix}{n / 1_000:.1f}K"
    return f"{prefix}{n:,.0f}"


def _fmt_number(n: float, *, pct: bool = False) -> str:
    if pct:
        return f"{n:.1f}%"
    a = abs(n)
    if a >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if a >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if a >= 10_000:
        return f"{n / 1_000:.1f}K"
    if a >= 100 or float(n).is_integer():
        return f"{n:,.0f}"
    return f"{n:,.2f}"


def _is_agent_page_id(pid: str) -> bool:
    return str(pid or "").startswith(AGENT_PAGE_PREFIX)


# --------------------------------------------------------------------------- naming
def agent_name_for_kpi(label: str) -> str:
    """'Total Inventory Value' → 'Inventory Value Agent' (deterministic, domain-agnostic)."""
    raw = re.sub(r"\([^)]*\)", " ", label or "")
    raw = re.sub(r"[%₹$]", " ", raw)
    raw = _LEAD_WORDS.sub("", raw.strip())
    risk = bool(_RISK_TAIL.search(raw.strip()))
    raw = _RISK_TAIL.sub("Risk", raw.strip()) if risk else raw
    words = [w for w in re.split(r"\s+", raw) if w]
    words = [w for w in words if w.lower() not in _STOP_WORDS] or words
    if len(words) > 4:
        words = words[:4]
    def _cap(w: str) -> str:
        if (w.isupper() and len(w) > 1) or any(c.isupper() for c in w[1:]):
            return w
        return "-".join(part.capitalize() for part in w.split("-"))

    core = " ".join(_cap(w) for w in words).strip()
    core = core or "KPI"
    if core.lower().endswith("agent"):
        return core
    return f"{core} Agent"


def _core_title(agent_name: str) -> str:
    return re.sub(r"\s+agent$", "", agent_name or "", flags=re.I).strip() or agent_name


def parse_prd_agents(prd: str) -> List[Dict[str, str]]:
    """Read the PRD 'AI Agents' section: '### 1. Inventory Value Agent' + KPI/Purpose bullets."""
    lines = (prd or "").split("\n")
    start = -1
    level = 2
    for i, ln in enumerate(lines):
        m = re.match(r"^(#{1,4})\s*(?:\d+[\.\)]\s*)?(?:ai\s+)?(?:kpi\s+)?agents?\b", ln.strip(), re.I)
        if m:
            start, level = i, len(m.group(1))
            break
    if start < 0:
        return []
    block: List[str] = []
    for ln in lines[start + 1 :]:
        m = re.match(r"^(#{1,6})\s+\S", ln.strip())
        if m and len(m.group(1)) <= level:
            break
        block.append(ln)

    def _is_head(ln: str) -> bool:
        t = ln.strip()
        if not t:
            return False
        if re.match(r"^#{3,6}\s+\S", t):
            return True
        t2 = re.sub(r"^(?:\d+[\.\)]|[-*•])\s*", "", t).strip().strip("*").strip()
        if re.search(r"^(kpi|purpose|objective|goal|focus|metrics?|charts?|data)\b", t2, re.I):
            return False
        return bool(re.match(r"^(?:\d+[\.\)]\s+|[-*•]\s+\**agent\s*\d)", t)) and bool(
            re.search(r"agent\b", t2, re.I)
        ) and len(t2.split()) <= 9

    groups: List[List[str]] = []
    for ln in block:
        if _is_head(ln):
            groups.append([ln])
        elif groups:
            groups[-1].append(ln)
    out: List[Dict[str, str]] = []
    for g in groups:
        head = re.sub(r"^(?:#{3,6}\s*|\d+[\.\)]\s*|[-*•]\s*)", "", g[0].strip()).strip().strip("*").strip()
        head = re.sub(r"^agent\s*\d+\s*[:\-–—]\s*", "", head, flags=re.I).strip()
        head = re.sub(r"\s*[:\-–—]\s*.*$", "", head).strip() if re.search(r"agent\s*[:\-–—]", head, re.I) else head
        head = re.sub(r"^\d+[\.\)]\s*", "", head).strip()
        if not re.search(r"agent\b", head, re.I):
            continue
        body = "\n".join(g[1:])
        km = re.search(r"(?im)\bkpi\b\s*[:\-–]\s*\**\s*([^\n*]+)", body)
        pm = re.search(r"(?im)\b(?:purpose|objective|goal|focus)\b\s*[:\-–]\s*\**\s*([^\n]+)", body)
        out.append(
            {
                "name": head,
                "kpi": km.group(1).strip() if km else "",
                "purpose": pm.group(1).strip().strip("*") if pm else "",
            }
        )
    return out[:MAX_AGENTS]


# --------------------------------------------------------------------------- PRD support
AGENTS_PRD_RULES = """
## AI Agents (one per Dashboard KPI) — REQUIRED, placed immediately after the Dashboard KPI definitions
Create one AI agent for EVERY KPI listed on the Dashboard (same count, same order — never invent extra agents).
Heading must be exactly `## AI Agents`. For each KPI write:
### N. <Short Name> Agent
- **KPI:** <exact Dashboard KPI label>
- **Purpose:** <one sentence: what the agent monitors and explains>
- **Metrics:** <3 KPI cards shown on the agent screen — the KPI itself plus two supporting metrics>
- **Charts:** Bar chart: <measure> by <category>; Donut chart: <measure> by <second dimension>; Line chart: <measure> Trend (only if the data has a date/month field)
- **Data fields:** <columns/fields from the prompt or uploaded data used by this agent>
Name agents after the KPI (e.g. KPI "Total Inventory Value" → "Inventory Value Agent"). The sidebar lists them under an **AI Agents** group as "1. <Name> Agent" with an "Agent 1" badge; each agent has its own screen "<Name> Overview".
"""


def render_agents_prd_section(specs: List[Dict[str, Any]]) -> str:
    lines = ["## AI Agents", "", "One AI agent per Dashboard KPI. Each agent has its own screen listed under the **AI Agents** sidebar group.", ""]
    for s in specs:
        core = s["core"]
        kpi = s["kpi"]["label"]
        lines += [
            f"### {s['order']}. {s['name']}",
            f"- **KPI:** {kpi}",
            f"- **Purpose:** {s['objective']}",
            f"- **Metrics:** {kpi}; Average and peak of the underlying measure; Top contributing category",
            f"- **Charts:** Bar chart: {core} by category; Donut chart: {core} by second dimension; Line chart: {core} Trend (when a date/month field exists)",
            "- **Data fields:** measure, category, secondary dimension and date columns that back this KPI",
            "",
        ]
    return "\n".join(lines).rstrip() + "\n"


def has_agents_section(prd: str) -> bool:
    return bool(re.search(r"(?im)^#{1,4}\s*(?:\d+[\.\)]\s*)?(?:ai\s+)?(?:kpi\s+)?agents?\b", prd or ""))


def ensure_agents_section(prd: str, requirement: str = "") -> str:
    """Guarantee the PRD has an 'AI Agents' section derived from the KPI list (idempotent)."""
    text = prd or ""
    if not text.strip() or has_agents_section(text):
        return text
    specs = derive_agent_specs(None, requirement=requirement, prd=text)
    if not specs:
        return text
    section = render_agents_prd_section(specs)
    m = re.search(r"(?im)^##\s+(?:\d+[\.\)]\s*)?(functional requirements|non-functional requirements)\b", text)
    if m:
        return text[: m.start()].rstrip() + "\n\n" + section + "\n" + text[m.start() :]
    return text.rstrip() + "\n\n" + section


# --------------------------------------------------------------------------- derivation
def _dashboard_page(defn: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    from app_builder.services.page_layout_intent import resolve_dashboard_page_id

    pages = [p for p in (defn.get("pages") or []) if isinstance(p, dict) and not _is_agent_page_id(p.get("id"))]
    nav = [n for n in (defn.get("navigation") or []) if isinstance(n, dict)]
    pairs = [(str(p.get("id") or ""), str(p.get("title") or "")) for p in pages]
    nav_ids = [str(n.get("pageId") or "") for n in nav if not _is_agent_page_id(n.get("pageId"))]
    dash_id = resolve_dashboard_page_id(pairs, nav_ids) or "dashboard"
    for p in pages:
        if str(p.get("id") or "") == dash_id:
            return p
    return pages[0] if pages else None


def _bag(defn: Dict[str, Any]) -> Dict[str, Any]:
    bag = defn.get("data")
    if not isinstance(bag, dict) or (not bag and isinstance(defn.get("mock"), dict)):
        bag = defn.get("mock") if isinstance(defn.get("mock"), dict) else {}
    return bag


def _dashboard_kpis(defn: Dict[str, Any]) -> List[Dict[str, str]]:
    page = _dashboard_page(defn)
    out: List[Dict[str, str]] = []
    if not page:
        return out
    for block in page.get("blocks") or []:
        if isinstance(block, dict) and block.get("type") == "kpiRow":
            for item in block.get("items") or []:
                if isinstance(item, dict) and item.get("label"):
                    out.append(
                        {
                            "label": str(item.get("label")),
                            "valueKey": str(item.get("valueKey") or slugify(str(item.get("label")))),
                            "pageId": str(page.get("id") or "dashboard"),
                            "dataKey": str(block.get("dataKey") or ""),
                        }
                    )
    return out


def planned_kpi_labels(requirement: str = "", prd: str = "") -> List[str]:
    """Early (pre-definition) KPI labels so the UI can seed agent cards immediately."""
    try:
        from app_builder.services.kpi_registry import extract_formal_kpi_labels

        labels = extract_formal_kpi_labels(prd=prd, requirement=requirement)
    except Exception:
        labels = []
    return labels[:MAX_AGENTS]


def derive_agent_specs(
    defn: Optional[Dict[str, Any]] = None,
    *,
    requirement: str = "",
    prd: str = "",
    labels: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Ordered AgentSpec dicts — one per Dashboard KPI (capped)."""
    kpis: List[Dict[str, str]] = []
    if defn is not None:
        kpis = _dashboard_kpis(defn)
    if not kpis:
        src = labels if labels is not None else planned_kpi_labels(requirement, prd)
        kpis = [{"label": str(l), "valueKey": slugify(str(l)), "pageId": "dashboard", "dataKey": ""} for l in src]
    # Drop data-padding KPIs (e.g. "customer", "Customer Satisfaction Rating") that the PRD/prompt never
    # declared: each declared label claims its single best-matching Dashboard KPI.
    formal = planned_kpi_labels(requirement, prd) if (requirement or prd) else []
    if formal and len(kpis) > len(formal):
        def _toks(x: str) -> List[str]:
            return [t for t in re.findall(r"[a-z0-9]+", x.lower()) if len(t) > 2]

        def _score(a: str, b: str) -> float:
            ta, tb = _toks(a), _toks(b)
            if not ta or not tb:
                return 0.0
            hit = sum(1 for x in ta if any(x == y or x.startswith(y) or y.startswith(x) for y in tb))
            return hit / max(len(ta), len(tb))

        claimed: set = set()
        for f in formal:
            best_i, best_s = -1, 0.0
            for i, k in enumerate(kpis):
                if i in claimed:
                    continue
                sc = _score(k["label"], f)
                if sc > best_s:
                    best_i, best_s = i, sc
            if best_i >= 0 and best_s >= 0.4:
                claimed.add(best_i)
        if claimed:
            kpis = [k for i, k in enumerate(kpis) if i in claimed]
    seen_labels: set = set()
    uniq: List[Dict[str, str]] = []
    for k in kpis:
        key = k["label"].strip().lower()
        if key in seen_labels:
            continue
        seen_labels.add(key)
        uniq.append(k)
    uniq = uniq[:MAX_AGENTS]

    prd_agents = parse_prd_agents(prd)
    specs: List[Dict[str, Any]] = []
    used_ids: set = set()
    used_names: set = set()
    total = len(uniq)
    for i, kpi in enumerate(uniq, start=1):
        pa = _match_prd_agent(prd_agents, kpi["label"], i - 1, total)
        name = (pa or {}).get("name") or agent_name_for_kpi(kpi["label"])
        if not re.search(r"agent\b", name, re.I):
            name = f"{name} Agent"
        base = name
        n = 2
        while name.lower() in used_names:
            name = f"{base} {n}"
            n += 1
        used_names.add(name.lower())
        sid = slugify(_core_title(name))
        base_id = sid
        n = 2
        while sid in used_ids:
            sid = f"{base_id}_{n}"
            n += 1
        used_ids.add(sid)
        core = _core_title(name)
        specs.append(
            {
                "id": sid,
                "order": i,
                "total": total,
                "name": name,
                "core": core,
                "badge": f"Agent {i}",
                "pageId": f"{AGENT_PAGE_PREFIX}{sid}",
                "path": f"/agents/{sid.replace('_', '-')}",
                "eventId": f"{AGENT_EVENT_PREFIX}{i}_{sid}",
                "kpi": {
                    "label": kpi["label"],
                    "valueKey": kpi["valueKey"],
                    "sourcePageId": kpi.get("pageId", "dashboard"),
                    "dataKey": kpi.get("dataKey", ""),
                },
                "objective": (pa or {}).get("purpose")
                or f"Monitors {kpi['label']} and explains what drives it across categories and over time.",
            }
        )
    return specs


def _match_prd_agent(
    prd_agents: List[Dict[str, str]], kpi_label: str, index: int, total: int
) -> Optional[Dict[str, str]]:
    if not prd_agents:
        return None
    low = kpi_label.lower()
    for pa in prd_agents:
        if pa.get("kpi") and pa["kpi"].strip().lower() == low:
            return pa
    if len(prd_agents) >= total and index < len(prd_agents):
        return prd_agents[index]
    return None


# --------------------------------------------------------------------------- data selection
def _source_rows(defn: Dict[str, Any]) -> List[Dict[str, Any]]:
    from app_builder.services.operational_metrics_compute import _primary_source_rows

    try:
        _, rows = _primary_source_rows(defn)
    except Exception:
        rows = []
    if rows and isinstance(rows[0], dict):
        return rows[:MAX_ROWS]
    bag = _bag(defn)
    table_keys: List[str] = []
    for page in defn.get("pages") or []:
        if not isinstance(page, dict) or _is_agent_page_id(page.get("id")):
            continue
        for block in page.get("blocks") or []:
            if isinstance(block, dict) and block.get("type") == "dataTable" and block.get("dataKey"):
                table_keys.append(str(block["dataKey"]))
    best: List[Dict[str, Any]] = []
    for key in table_keys + [k for k in bag if k not in table_keys]:
        val = bag.get(key)
        if (
            isinstance(val, list)
            and val
            and isinstance(val[0], dict)
            and len(val) >= len(best)
            and not str(key).startswith("agent_")
            and len(val[0]) >= 3
        ):
            numeric = sum(1 for v in val[0].values() if _num(v) is not None)
            if numeric >= 1:
                best = val
                if str(key) in table_keys:
                    break
    return best[:MAX_ROWS]


def _column_roles(rows: List[Dict[str, Any]], defn: Dict[str, Any]) -> Dict[str, Any]:
    meta = defn.get("meta") if isinstance(defn.get("meta"), dict) else {}
    profile = meta.get("dataProfile") if isinstance(meta.get("dataProfile"), dict) else None
    fields = list(rows[0].keys()) if rows else []
    if not profile or not profile.get("columns"):
        from app_builder.services.data_profile import profile_columns

        profile = profile_columns(rows, [{"field": f, "header": _humanize(f)} for f in fields])
    sample = rows[: min(len(rows), 400)]
    numeric: List[str] = []
    categorical: List[Tuple[str, int]] = []
    time_fields: List[str] = []
    for f in fields:
        vals = [r.get(f) for r in sample if r.get(f) not in (None, "")]
        if not vals:
            continue
        num_hits = sum(1 for v in vals if _num(v) is not None)
        uniq = {str(v).strip() for v in vals}
        role = next((c.get("role") for c in profile.get("columns") or [] if c.get("field") == f), "")
        if role == "date" or re.search(r"month|period|week|quarter|year|date|_at$|timestamp", f, re.I):
            time_fields.append(f)
            continue
        if _ID_NAME.search(f):
            continue
        if len(vals) >= 6 and len(uniq) / len(vals) > 0.8 and num_hits < len(vals) * 0.8:
            continue  # identifier-like text column (one value per row)
        if num_hits >= max(1, int(len(vals) * 0.8)) and role != "category":
            numeric.append(f)
            continue
        if 2 <= len(uniq) <= 24:
            categorical.append((f, len(uniq)))
    # prefer small cardinality categories (more readable charts) but at least 3 buckets
    categorical.sort(key=lambda kv: (0 if 3 <= kv[1] <= 12 else 1, kv[1]))
    return {
        "profile": profile,
        "numeric": numeric,
        "categorical": [f for f, _ in categorical],
        "time": time_fields,
    }


def _related(label: str, value_key: str, field: str) -> bool:
    """True when the column name shares a word (or stem) with the KPI label."""
    lt = [t for t in re.split(r"[^a-z0-9]+", f"{label} {value_key}".lower()) if len(t) > 2]
    ft = [t for t in re.split(r"[^a-z0-9]+", str(field).lower()) if len(t) > 2]
    return any(a == b or (len(a) >= 4 and len(b) >= 4 and (a.startswith(b[:4]) or b.startswith(a[:4]))) for a in lt for b in ft)


def _pick_measure(label: str, value_key: str, rows: List[Dict[str, Any]], roles: Dict[str, Any]) -> str:
    from app_builder.services.operational_metrics_compute import _best_numeric_field_for_label

    try:
        best = _best_numeric_field_for_label(label, value_key, rows)
    except Exception:
        best = ""
    profile = roles["profile"]
    pm = str(profile.get("primaryMeasure") or "")
    tokens = {t for t in re.split(r"[^a-z0-9]+", f"{label} {value_key}".lower()) if len(t) > 2}
    scored = sorted(
        roles["numeric"],
        key=lambda f: -sum(1 for t in tokens if t in f.lower()),
    )
    for cand in (best, pm, scored[0] if scored else ""):
        # Never chart an unrelated column (e.g. "Output units" for "Open Tickets") — use record counts instead.
        if cand and cand in roles["numeric"] and _related(label, value_key, cand):
            return cand
    return ""


def _agg_mode(field: str, label: str) -> str:
    blob = f"{field} {label}"
    return "mean" if _RATE_FIELD.search(blob) else "sum"


def _group(
    rows: List[Dict[str, Any]], dim: str, measure: str, mode: str, *, limit: int = 10
) -> List[Dict[str, Any]]:
    sums: Dict[str, float] = defaultdict(float)
    counts: Dict[str, int] = defaultdict(int)
    for r in rows:
        key = str(r.get(dim) if r.get(dim) not in (None, "") else "Unknown").strip()
        if measure:
            v = _num(r.get(measure))
            if v is None:
                continue
            sums[key] += v
        else:
            sums[key] += 1
        counts[key] += 1
    items = []
    for k, total in sums.items():
        val = total / counts[k] if (mode == "mean" and counts[k]) else total
        items.append({"name": k, "value": round(val, 2)})
    items.sort(key=lambda it: -it["value"])
    return items[:limit]


def _time_bucket(raw: Any) -> Tuple[str, str]:
    """Return (sortable_key, label)."""
    text = str(raw).strip()
    if re.fullmatch(r"\d{4}-\d{2}(-\d{2})?.*", text):
        try:
            dt = datetime.fromisoformat(text[:10] if len(text) >= 10 else text + "-01")
            return dt.strftime("%Y-%m"), dt.strftime("%b %Y")
        except ValueError:
            pass
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", text)
    if m:
        for fmt in ("%d/%m/%Y", "%m/%d/%Y"):
            try:
                dt = datetime.strptime(text, fmt)
                return dt.strftime("%Y-%m"), dt.strftime("%b %Y")
            except ValueError:
                continue
    months = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    low = text.lower()[:3]
    if low in months:
        return f"{months.index(low):02d}", text
    return text, text


def _trend(rows: List[Dict[str, Any]], time_field: str, measure: str, mode: str) -> List[Dict[str, Any]]:
    sums: Dict[str, float] = defaultdict(float)
    counts: Dict[str, int] = defaultdict(int)
    labels: Dict[str, str] = {}
    for r in rows:
        if r.get(time_field) in (None, ""):
            continue
        sk, lab = _time_bucket(r.get(time_field))
        v = _num(r.get(measure)) if measure else 1.0
        if v is None:
            continue
        sums[sk] += v
        counts[sk] += 1
        labels[sk] = lab
    out = []
    for sk in sorted(sums):
        val = sums[sk] / counts[sk] if mode == "mean" else sums[sk]
        out.append({"period": labels[sk], "value": round(val, 2)})
    return out[-24:] if len(out) >= 2 else []


# --------------------------------------------------------------------------- build (staged)
class AgentBuild:
    """Mutable state for one agent while it is being built (stages are individually reportable)."""

    def __init__(self, spec: Dict[str, Any], defn: Dict[str, Any], rows: List[Dict[str, Any]], roles: Dict[str, Any]):
        self.spec = spec
        self.defn = defn
        self.rows = rows
        self.roles = roles
        self.measure = ""
        self.mode = "sum"
        self.dim1 = ""
        self.dim2 = ""
        self.time = ""
        self.cards: List[Dict[str, Any]] = []
        self.kpi_bundle: Dict[str, Any] = {}
        self.blocks: List[Dict[str, Any]] = []
        self.data: Dict[str, Any] = {}
        self.charts_meta: List[Dict[str, str]] = []

    # stage: bind --------------------------------------------------------------
    def bind(self) -> str:
        kpi = self.spec["kpi"]
        if self.rows:
            self.measure = _pick_measure(kpi["label"], kpi["valueKey"], self.rows, self.roles)
            self.mode = _agg_mode(self.measure, kpi["label"])
            cats = list(self.roles["categorical"])
            # rotate so agents differ: agent i starts from a different category when possible
            if cats:
                shift = (int(self.spec["order"]) - 1) % len(cats)
                cats = cats[shift:] + cats[:shift]
            self.dim1 = cats[0] if cats else ""
            self.dim2 = next((c for c in cats[1:] if c != self.dim1), "")
            if not self.dim2 and len(cats) > 1:
                self.dim2 = cats[1]
            self.time = self.roles["time"][0] if self.roles["time"] else ""
        bits = [b for b in (self.measure, self.dim1, self.dim2, self.time) if b]
        return "Bound to " + ", ".join(bits) if bits else "No row-level columns — using Dashboard values"

    # stage: cards -------------------------------------------------------------
    def build_cards(self) -> str:
        spec = self.spec
        kpi = spec["kpi"]
        bag = _bag(self.defn)
        dash_value: Any = None
        for key in (kpi.get("dataKey"), f"kpis_{kpi.get('sourcePageId', 'dashboard')}", "kpis_dashboard"):
            bundle = bag.get(key) if key else None
            if isinstance(bundle, dict) and kpi["valueKey"] in bundle:
                dash_value = bundle[kpi["valueKey"]]
                break
        if dash_value in (None, ""):
            flat = bag.get(kpi["valueKey"])
            if isinstance(flat, (str, int, float)):
                dash_value = flat
        if dash_value in (None, ""):
            dash_value = "—"
        pk = f"{spec['id']}_primary"
        cards = [{"label": kpi["label"], "valueKey": pk, "color": "primary"}]
        bundle: Dict[str, Any] = {pk: dash_value}

        pct = bool(re.search(r"pct|percent|rate|ratio|%", f"{self.measure} {kpi['label']}", re.I))
        cur = re.match(r"^\s*([₹$€£])", str(dash_value))
        prefix = cur.group(1) if cur else ""

        def fmt(v: float) -> str:
            return _fmt_money(v, prefix) if prefix else _fmt_number(v, pct=pct)

        if self.rows and self.measure:
            nums = [v for v in (_num(r.get(self.measure)) for r in self.rows) if v is not None]
            if nums:
                avg = sum(nums) / len(nums)
                cards.append({"label": f"Avg {_humanize(self.measure)}", "valueKey": f"{spec['id']}_avg", "color": "info"})
                bundle[f"{spec['id']}_avg"] = fmt(avg)
                top_val = max(nums)
                cards.append({"label": f"Peak {_humanize(self.measure)}", "valueKey": f"{spec['id']}_peak", "color": "warning"})
                bundle[f"{spec['id']}_peak"] = fmt(top_val)
        if self.rows and self.dim1 and len(cards) < 3:
            grp = _group(self.rows, self.dim1, self.measure, self.mode, limit=1)
            if grp:
                cards.append({"label": f"Top {_humanize(self.dim1)}", "valueKey": f"{spec['id']}_top", "color": "success"})
                bundle[f"{spec['id']}_top"] = grp[0]["name"]
        if len(cards) < 3 and self.rows:
            cards.append({"label": "Records Analysed", "valueKey": f"{spec['id']}_records", "color": "info"})
            bundle[f"{spec['id']}_records"] = f"{len(self.rows):,}"
        if len(cards) < 2:
            # no rows at all: still give the agent a status card so the screen is never empty
            cards.append({"label": "Agent Status", "valueKey": f"{spec['id']}_status", "color": "success"})
            bundle[f"{spec['id']}_status"] = "Active"
        self.cards = cards[:3]
        self.kpi_bundle = {k: v for k, v in bundle.items() if k in {c["valueKey"] for c in self.cards}}
        return f"{len(self.cards)} KPI cards computed"

    # stage: charts ------------------------------------------------------------
    def build_charts(self) -> str:
        spec = self.spec
        sid = spec["id"]
        blocks: List[Dict[str, Any]] = []
        data: Dict[str, Any] = {}
        label = _humanize(self.measure) if self.measure else spec["core"]

        if self.rows and self.dim1:
            grp = _group(self.rows, self.dim1, self.measure, self.mode, limit=10)
            if len(grp) >= 2:
                key = f"agent_{sid}_by_{slugify(self.dim1)}"
                data[key] = grp
                blocks.append(
                    {
                        "type": "barChart",
                        "title": f"{spec['core']} by {_humanize(self.dim1)}",
                        "dataKey": key,
                        "xAxisKey": "name",
                        "series": [{"dataKey": "value", "name": label}],
                    }
                )
                self.charts_meta.append({"type": "bar", "dimension": self.dim1, "measure": self.measure})
        if self.rows and (self.dim2 or self.time or self.dim1):
            pie_dim = self.dim2
            grp2: List[Dict[str, Any]] = []
            if pie_dim:
                grp2 = _group(self.rows, pie_dim, self.measure, self.mode, limit=8)
            if len([g for g in grp2 if g["value"] > 0]) < 2 and self.time:
                periods = [
                    {"name": t["period"], "value": t["value"]}
                    for t in _trend(self.rows, self.time, self.measure, self.mode)
                ]
                if 2 <= len(periods) <= 6:  # a many-slice donut by period is unreadable
                    pie_dim = self.time
                    grp2 = periods
            if len([g for g in grp2 if g["value"] > 0]) < 2 and self.dim1:
                pie_dim = self.dim1
                grp2 = _group(self.rows, pie_dim, self.measure, self.mode, limit=8)
            if pie_dim and len([g for g in grp2 if g["value"] > 0]) >= 2:
                key = f"agent_{sid}_share_{slugify(pie_dim)}"
                data[key] = grp2
                blocks.append(
                    {
                        "type": "pieChart",
                        "title": f"{spec['core']} by {_humanize(pie_dim)}",
                        "dataKey": key,
                    }
                )
                self.charts_meta.append({"type": "donut", "dimension": pie_dim, "measure": self.measure})
        if self.rows and self.time:
            tr = _trend(self.rows, self.time, self.measure, self.mode)
            if tr:
                key = f"agent_{sid}_trend"
                data[key] = tr
                blocks.append(
                    {
                        "type": "lineChart",
                        "title": f"{spec['core']} Trend",
                        "dataKey": key,
                        "xAxisKey": "period",
                        "series": [{"dataKey": "value", "name": label}],
                    }
                )
                self.charts_meta.append({"type": "line", "dimension": self.time, "measure": self.measure})
        # no row-level data → reuse an existing app chart so the page is never blank
        if not blocks:
            blocks, data = self._borrow_existing_charts()
        self.blocks = blocks
        self.data = data
        return f"{len(blocks)} charts built"

    def _borrow_existing_charts(self) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        bag = _bag(self.defn)
        sid = self.spec["id"]
        blocks: List[Dict[str, Any]] = []
        data: Dict[str, Any] = {}
        for page in self.defn.get("pages") or []:
            if not isinstance(page, dict) or _is_agent_page_id(page.get("id")):
                continue
            for block in page.get("blocks") or []:
                if not isinstance(block, dict) or block.get("type") not in ("barChart", "pieChart", "lineChart"):
                    continue
                dk = str(block.get("dataKey") or "")
                val = bag.get(dk)
                if not (isinstance(val, list) and val):
                    continue
                key = f"agent_{sid}_{slugify(dk)}"[:60]
                data[key] = [dict(r) for r in val if isinstance(r, dict)]
                nb = dict(block)
                nb["dataKey"] = key
                nb["title"] = f"{self.spec['core']} · {block.get('title') or ''}".strip(" ·")
                blocks.append(nb)
                if len(blocks) >= 2:
                    return blocks, data
        return blocks, data

    # stage: assemble ----------------------------------------------------------
    def assemble(self) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        spec = self.spec
        page_id = spec["pageId"]
        kpi_key = f"kpis_{page_id}"
        blocks: List[Dict[str, Any]] = [
            {"type": "kpiRow", "dataKey": kpi_key, "items": self.cards},
            *self.blocks,
        ]
        data = {kpi_key: self.kpi_bundle, **self.data}
        page = {
            "id": page_id,
            "title": spec["name"],
            "subtitle": f"{spec['core']} Overview — {spec['objective']}",
            "blocks": blocks,
            "kind": "agent",
            "agentId": spec["id"],
        }
        nav = {
            "label": f"{spec['order']}. {spec['name']}",
            "path": spec["path"],
            "icon": "SmartToy",
            "pageId": page_id,
            "group": AGENT_GROUP,
            "badge": spec["badge"],
        }
        meta_entry = {
            "id": spec["id"],
            "order": spec["order"],
            "name": spec["name"],
            "badge": spec["badge"],
            "pageId": page_id,
            "path": spec["path"],
            "kpi": spec["kpi"],
            "objective": spec["objective"],
            "measure": self.measure,
            "dimensions": [d for d in (self.dim1, self.dim2) if d],
            "timeField": self.time,
            "charts": self.charts_meta,
            "cards": [c["label"] for c in self.cards],
            "status": "ready",
        }
        return page, nav, {"meta": meta_entry, "data": data}


def prepare_agent_context(defn: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows = _source_rows(defn)
    roles = _column_roles(rows, defn) if rows else {"profile": {}, "numeric": [], "categorical": [], "time": []}
    return rows, roles


def build_agent_artifacts(
    spec: Dict[str, Any], defn: Dict[str, Any], rows: List[Dict[str, Any]], roles: Dict[str, Any]
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    b = AgentBuild(spec, defn, rows, roles)
    b.bind()
    b.build_cards()
    b.build_charts()
    return b.assemble()


# --------------------------------------------------------------------------- merge / strip
def strip_kpi_agents(defn: Dict[str, Any]) -> Dict[str, Any]:
    """Remove agent pages, nav, meta and data so the step can be re-applied cleanly."""
    if not isinstance(defn, dict):
        return defn
    out = dict(defn)
    pages = [p for p in (out.get("pages") or []) if not (isinstance(p, dict) and _is_agent_page_id(p.get("id")))]
    nav = [n for n in (out.get("navigation") or []) if not (isinstance(n, dict) and _is_agent_page_id(n.get("pageId")))]
    out["pages"] = pages
    out["navigation"] = nav
    for bag_name in ("data", "mock"):
        bag = out.get(bag_name)
        if isinstance(bag, dict):
            out[bag_name] = {
                k: v for k, v in bag.items() if not (str(k).startswith("agent_") or str(k).startswith("kpis_agent_"))
            }
    meta = dict(out.get("meta") or {})
    if meta.get("agents"):
        meta["agents"] = []
    caps = [c for c in (meta.get("capabilities") or []) if c != CAPABILITY]
    if "capabilities" in meta:
        meta["capabilities"] = caps
    out["meta"] = meta
    return out


def agents_applicable(defn: Dict[str, Any]) -> bool:
    meta = defn.get("meta") if isinstance(defn.get("meta"), dict) else {}
    caps = meta.get("capabilities") or []
    if str(meta.get("domain") or "").lower() == "sap" or "sap_similar_tickets" in caps:
        return False
    return True


def merge_agent_results(
    defn: Dict[str, Any], results: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]]
) -> Dict[str, Any]:
    out = strip_kpi_agents(defn)
    if not results:
        return out
    results = sorted(results, key=lambda r: int(r[2]["meta"]["order"]))
    # Drop generic pages the PRD/LLM produced from the "## AI Agents" headings (e.g. "Aging Agent"):
    # the real agent screens replace them.
    def _norm(t: Any) -> str:
        return re.sub(r"^\d+[\.\)]\s*", "", str(t or "").strip()).lower()

    agent_titles: set = set()
    for _, _, extra in results:
        m = extra["meta"]
        agent_titles.update({_norm(m.get("name")), _norm(m.get("core")), _norm(f"{m.get('core')} agent")})
    agent_titles.discard("")
    for _, _, extra in results:
        agent_titles.add(_norm((extra["meta"].get("kpi") or {}).get("label")))
    agent_titles.discard("")
    dup_ids = {
        str(p.get("id"))
        for p in (out.get("pages") or [])
        if isinstance(p, dict) and _norm(p.get("title")) in agent_titles
        and re.match(r"^(s\d{2,3}|agent\w*|page_?\d+)$", str(p.get("id") or ""), re.I)
        and str(p.get("id") or "").lower() not in ("dashboard", "analytics", "predict", "observability")
    }
    pages = [p for p in (out.get("pages") or []) if str(p.get("id")) not in dup_ids]
    nav = [
        n for n in (out.get("navigation") or [])
        if str(n.get("pageId")) not in dup_ids
    ]
    bag = dict(_bag(out))
    agents_meta: List[Dict[str, Any]] = []
    new_pages = [r[0] for r in results]
    new_nav = [r[1] for r in results]
    for _, _, extra in results:
        bag.update(extra["data"])
        agents_meta.append(extra["meta"])

    obs_idx = next(
        (i for i, n in enumerate(nav) if "observability" in str(n.get("pageId") or "").lower()), len(nav)
    )
    nav[obs_idx:obs_idx] = new_nav
    obs_page = next(
        (i for i, p in enumerate(pages) if "observability" in str(p.get("id") or "").lower()), len(pages)
    )
    pages[obs_page:obs_page] = new_pages

    out["pages"] = pages
    out["navigation"] = nav
    out["data"] = bag
    out["mock"] = dict(bag)
    meta = dict(out.get("meta") or {})
    meta["agents"] = agents_meta
    caps = list(meta.get("capabilities") or [])
    if CAPABILITY not in caps:
        caps.append(CAPABILITY)
    meta["capabilities"] = caps
    out["meta"] = meta
    return out


def apply_kpi_agents(defn: Dict[str, Any], *, requirement: str = "", prd: str = "") -> Dict[str, Any]:
    """Sync, idempotent: add one agent screen per Dashboard KPI. Never raises."""
    try:
        if not isinstance(defn, dict) or not agents_applicable(defn):
            return defn
        base = strip_kpi_agents(defn)
        meta = base.get("meta") if isinstance(base.get("meta"), dict) else {}
        req = requirement or str(meta.get("requirement") or "")
        specs = derive_agent_specs(base, requirement=req, prd=prd)
        if not specs:
            return base
        rows, roles = prepare_agent_context(base)
        results = [build_agent_artifacts(s, base, rows, roles) for s in specs]
        return merge_agent_results(base, results)
    except Exception as exc:  # pragma: no cover - defensive; the app must still build
        logger.warning("[kpi_agents] skipped (%s)", exc, exc_info=True)
        return defn


# --------------------------------------------------------------------------- async parallel phase
def event_payload(
    spec: Dict[str, Any],
    event: str,
    message: str,
    *,
    stage: str,
    pct: int,
) -> Dict[str, Any]:
    return {
        "event": event,
        "agent": spec["eventId"],
        "agent_name": spec["name"],
        "group": AGENT_EVENT_GROUP,
        "agent_index": spec["order"],
        "agent_total": spec["total"],
        "stage": stage,
        "progress_pct": pct,
        "message": message,
    }


def planned_event(specs: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "event": "agents_planned",
        "group": AGENT_EVENT_GROUP,
        "agents": [
            {
                "agent": s["eventId"],
                "agent_name": s["name"],
                "badge": s["badge"],
                "agent_index": s["order"],
                "agent_total": s["total"],
                "kpi": s["kpi"]["label"],
                "objective": s["objective"],
            }
            for s in specs
        ],
    }


async def run_kpi_agents_phase(
    defn: Dict[str, Any],
    emit: EmitFn,
    *,
    requirement: str = "",
    prd: str = "",
    concurrency: int = 6,
) -> Dict[str, Any]:
    """Build every agent in parallel while streaming per-agent stage + percent events."""
    if not isinstance(defn, dict) or not agents_applicable(defn):
        return defn
    base = strip_kpi_agents(defn)
    meta = base.get("meta") if isinstance(base.get("meta"), dict) else {}
    req = requirement or str(meta.get("requirement") or "")
    specs = derive_agent_specs(base, requirement=req, prd=prd)
    if not specs:
        return base
    await emit(planned_event(specs))
    rows, roles = await asyncio.to_thread(prepare_agent_context, base)
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _one(spec: Dict[str, Any]):
        async with sem:
            await _beat(0.12 * (int(spec["order"]) - 1))
            await emit(event_payload(spec, "agent_start", f"{spec['name']}: deriving spec from KPI «{spec['kpi']['label']}»", stage="spec", pct=STAGE_PCT["spec"]))
            b = AgentBuild(spec, base, rows, roles)
            msg = await asyncio.to_thread(b.bind)
            await _beat()
            await emit(event_payload(spec, "agent_progress", f"{spec['name']}: {msg}", stage="bind", pct=STAGE_PCT["bind"]))
            msg = await asyncio.to_thread(b.build_cards)
            await _beat()
            await emit(event_payload(spec, "agent_progress", f"{spec['name']}: {msg}", stage="cards", pct=STAGE_PCT["cards"]))
            msg = await asyncio.to_thread(b.build_charts)
            await _beat()
            await emit(event_payload(spec, "agent_progress", f"{spec['name']}: {msg}", stage="charts", pct=STAGE_PCT["charts"]))
            result = await asyncio.to_thread(b.assemble)
            await _beat()
            await emit(event_payload(spec, "agent_progress", f"{spec['name']}: screen «{spec['core']} Overview» assembled", stage="assemble", pct=STAGE_PCT["assemble"]))
            return result

    settled = await asyncio.gather(*[_one(s) for s in specs], return_exceptions=True)
    results: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
    for spec, res in zip(specs, settled):
        if isinstance(res, Exception):
            logger.warning("[kpi_agents] %s failed (%s) — retrying synchronously", spec["name"], res)
            try:
                res = build_agent_artifacts(spec, base, rows, roles)
            except Exception as exc:
                await emit(event_payload(spec, "agent_error", f"{spec['name']} failed: {exc}", stage="assemble", pct=STAGE_PCT["assemble"]))
                continue
        results.append(res)
    return merge_agent_results(base, results)


async def run_agent_codegen_events(
    defn: Dict[str, Any],
    emit: EmitFn,
    *,
    stage: str,
    verb: str,
) -> None:
    """Emit one per-agent progress event for the coding / routing / verify stages (parallel)."""
    meta = defn.get("meta") if isinstance(defn.get("meta"), dict) else {}
    agents = meta.get("agents") or []
    if not agents:
        return
    pages = {str(p.get("id")): p for p in (defn.get("pages") or []) if isinstance(p, dict)}
    bag = _bag(defn)

    async def _one(a: Dict[str, Any]) -> None:
        await _beat(0.10 * max(0, int(a.get("order") or 1) - 1))
        spec = {
            "eventId": f"{AGENT_EVENT_PREFIX}{a['order']}_{a['id']}",
            "name": a["name"],
            "order": a["order"],
            "total": len(agents),
        }
        page = pages.get(str(a.get("pageId")), {})
        if stage == "code":
            msg = f"{a['name']}: serialized «{page.get('title', a['name'])}» ({len(page.get('blocks') or [])} blocks) into data.json"
        elif stage == "route":
            msg = f"{a['name']}: route {a.get('path')} → PageRenderer({a.get('pageId')})"
        else:
            keys = [str(b.get("dataKey")) for b in (page.get("blocks") or []) if isinstance(b, dict) and b.get("dataKey")]
            missing = [k for k in keys if not bag.get(k)]
            if missing:
                await emit(event_payload(spec, "agent_error", f"{a['name']}: empty data for {', '.join(missing)}", stage=stage, pct=STAGE_PCT["route"]))
                return
            msg = f"{a['name']}: verified {len(keys)} data bindings"
        done = stage == "verify"
        await emit(
            event_payload(
                spec,
                "agent_complete" if done else "agent_progress",
                msg if not done else f"{a['name']} ready — {verb}",
                stage=stage,
                pct=STAGE_PCT[stage],
            )
        )

    await asyncio.gather(*[_one(a) for a in agents])
