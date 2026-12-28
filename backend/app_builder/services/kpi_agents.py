"""Dynamic AI agents for generated apps.

When the prompt names agents (for example "1. Inventory Agent detects insufficient
available stock."), each named agent owns a screen built from that responsibility:
finding cards, charts, and a table of the matching records. Dashboard KPIs stay on
the Dashboard. If the prompt names no agents, one agent is still created per
Dashboard KPI so older prompts keep working.

Public API
----------
- ``parse_named_agents``  : read agent names and responsibilities from the prompt.
- ``derive_agent_specs``  : named agents, or Dashboard KPIs, → ordered ``AgentSpec`` dicts.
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
_PO_WORD = re.compile(r"\bPo\b")


def _humanize(field: str) -> str:
    text = re.sub(r"\s+", " ", re.sub(r"[_\-]+", " ", field or "")).strip().title()
    text = _PO_WORD.sub("PO", text)
    return _UNIT_TAIL.sub("", text) or text


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_")


def _find_col(fields: List[str], *aliases: str) -> str:
    """Match a column by normalized header, including 'Stock Qty' → stock_qty."""
    norms = {_norm_key(f): f for f in fields}
    for alias in aliases:
        key = _norm_key(alias)
        if key in norms:
            return norms[key]
    for alias in aliases:
        key = _norm_key(alias)
        if not key:
            continue
        for field in fields:
            tokens = _norm_key(field).split("_")
            if key in tokens or _norm_key(field).endswith("_" + key):
                return field
    return ""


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


_NAMED_AGENT_LINE = re.compile(
    r"^(?:\*\*)?\s*"
    r"([A-Za-z][A-Za-z0-9/&'-]*(?:\s+[A-Za-z][A-Za-z0-9/&'-]*){0,4}\s+Agent)"
    r"\b(?:\*\*)?\s*(.*)$",
    re.I,
)


def _title_agent_name(name: str) -> str:
    words = re.sub(r"\s+", " ", (name or "").strip()).split(" ")
    out = []
    for w in words:
        if w.lower() == "agent":
            out.append("Agent")
        elif w.isupper() and len(w) > 1:
            out.append(w)
        else:
            out.append(w[:1].upper() + w[1:])
    text = " ".join(out).strip()
    if text and not re.search(r"\bAgent$", text):
        text = f"{text} Agent"
    return text


def _clean_agent_purpose(text: str) -> str:
    purpose = re.sub(r"^[\s:\-–—*]+", "", text or "").strip().strip("*").strip()
    purpose = re.sub(r"\s+", " ", purpose)
    # One-line prompts run on into the next section ("… orders. Dashboard KPIs: …").
    purpose = re.split(r"(?<=[a-z0-9)])\.\s+(?=[A-Z])", purpose, maxsplit=1)[0]
    return purpose.strip().rstrip(").;,").rstrip(".").strip()


def _agent_list_lines(text: str) -> List[str]:
    """Prompt lines with inline numbered items ('AI Agents: 1. … 2. …', '(1. … 2. …)') split apart."""
    from app_builder.services.kpi_registry import normalize_prompt_text

    norm = normalize_prompt_text(text)
    norm = re.sub(r"(?<=[^\n])(?<=[\s(\[:;,])(\d{1,2})[\.\)]\s+(?=[*A-Za-z])", r"\n\1. ", norm)
    return norm.split("\n")


def parse_named_agents(text: str) -> List[Dict[str, str]]:
    """Read lines such as '1. Inventory Agent detects insufficient available stock.'"""
    if not text:
        return []
    out: List[Dict[str, str]] = []
    seen: set = set()
    for raw in _agent_list_lines(str(text)):
        line = raw.strip()
        if not line or line.startswith("#"):
            heading = re.sub(r"^#{1,6}\s*", "", line).strip()
            line = heading
        line = re.sub(r"^(?:\d+[\.\)]\s*|[-*•]\s*)", "", line).strip()
        line = line.strip("*").strip()
        if re.match(r"^(?:ai\s+)?agents?\b", line, re.I) and not re.search(r"\bagent\b.+\b(?:detect|discover|classif|monitor|identif|watch|find)", line, re.I):
            continue
        m = _NAMED_AGENT_LINE.match(line)
        if not m:
            continue
        name = _title_agent_name(m.group(1))
        if name.lower() in {"ai agent", "kpi agent", "the agent", "an agent"}:
            continue
        purpose = _clean_agent_purpose(m.group(2))
        # A bare name with no responsibility is still an agent when it was listed as one.
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append({"name": name, "purpose": purpose, "kpi": ""})
        if len(out) >= MAX_AGENTS:
            break
    return out


def declared_agents(requirement: str = "", prd: str = "") -> List[Dict[str, str]]:
    """Agents the user named. The requirement wins over a generated PRD section."""
    named = parse_named_agents(requirement)
    if named:
        return named
    prd_agents = parse_prd_agents(prd)
    # PRD sections written from Dashboard KPIs carry a KPI bullet and no user responsibility.
    # Only treat a PRD list as declared when at least one agent has a purpose and no KPI tie.
    if prd_agents and any(a.get("purpose") for a in prd_agents) and not any(a.get("kpi") for a in prd_agents):
        return [
            {"name": _title_agent_name(a["name"]), "purpose": a.get("purpose") or "", "kpi": ""}
            for a in prd_agents
        ]
    return []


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
        head = re.sub(r"^\d+[\.\)]\s*", "", head).strip()
        inline_purpose = ""
        named = _NAMED_AGENT_LINE.match(head)
        if named:
            head = _title_agent_name(named.group(1))
            inline_purpose = _clean_agent_purpose(named.group(2))
        else:
            head = re.sub(r"\s*[:\-–—]\s*.*$", "", head).strip() if re.search(r"agent\s*[:\-–—]", head, re.I) else head
        if not re.search(r"agent\b", head, re.I):
            continue
        body = "\n".join(g[1:])
        km = re.search(r"(?im)\bkpi\b\s*[:\-–]\s*\**\s*([^\n*]+)", body)
        pm = re.search(r"(?im)\b(?:purpose|objective|goal|focus)\b\s*[:\-–]\s*\**\s*([^\n]+)", body)
        purpose = (pm.group(1).strip().strip("*") if pm else "") or inline_purpose
        out.append(
            {
                "name": head,
                "kpi": km.group(1).strip() if km else "",
                "purpose": purpose,
            }
        )
    return out[:MAX_AGENTS]


# --------------------------------------------------------------------------- PRD support
AGENTS_PRD_RULES = """
## AI Agents — REQUIRED, placed immediately after the Application Pages
Agents are separate from Dashboard KPIs. Do NOT create one agent per Dashboard KPI.
If the user prompt lists agents, copy those agents exactly: same names, same order, same responsibilities. Never add, drop, rename, or replace them with KPI agents.
If the user prompt lists no agents, create one agent per Dashboard KPI (same count and order).
Heading must be exactly `## AI Agents`. For each agent write:
### N. <Agent Name>
- **Purpose:** <the responsibility from the user prompt, one sentence>
- **Findings:** <the records this agent must detect, using columns from the prompt or uploaded data>
- **Metrics:** <3 cards that describe this agent's findings — counts, share, and the top affected group>
- **Charts:** Bar chart of the findings by the main group; Donut chart by a second group; Line chart Trend when a date/month field exists
- **Table:** <the affected records, with the columns needed to explain the finding>
- **Data fields:** <columns from the prompt or uploaded data used by this agent>
The sidebar lists agents under an **AI Agents** group using the agent name only (no number prefix) and an "Agent N" badge. Each agent has its own screen.
"""


def render_agents_prd_section(specs: List[Dict[str, Any]]) -> str:
    named = bool(specs and specs[0].get("named"))
    intro = (
        "Agents named in the requirement. Each agent has its own screen listed under the **AI Agents** sidebar group. Dashboard KPIs stay on the Dashboard."
        if named
        else "One AI agent per Dashboard KPI. Each agent has its own screen listed under the **AI Agents** sidebar group."
    )
    lines = ["## AI Agents", "", intro, ""]
    for s in specs:
        core = s["core"]
        focus = s["kpi"]["label"]
        lines += [
            f"### {s['order']}. {s['name']}",
            f"- **Purpose:** {s['objective']}",
        ]
        if named:
            lines += [
                f"- **Findings:** {focus}",
                f"- **Metrics:** {focus} count; Share of records; Top affected group",
                f"- **Charts:** Bar chart: {focus} by group; Donut chart: {focus} share; Line chart: {focus} Trend (when a date/month field exists)",
                f"- **Table:** Records that match this agent's finding",
                "- **Data fields:** columns that identify the finding, the affected group, and the date",
                "",
            ]
        else:
            lines += [
                f"- **KPI:** {focus}",
                f"- **Metrics:** {focus}; Average and peak of the underlying measure; Top contributing category",
                f"- **Charts:** Bar chart: {core} by category; Donut chart: {core} by second dimension; Line chart: {core} Trend (when a date/month field exists)",
                "- **Data fields:** measure, category, secondary dimension and date columns that back this KPI",
                "",
            ]
    return "\n".join(lines).rstrip() + "\n"


def has_agents_section(prd: str) -> bool:
    return bool(re.search(r"(?im)^#{1,4}\s*(?:\d+[\.\)]\s*)?(?:ai\s+)?(?:kpi\s+)?agents?\b", prd or ""))


def _upsert_agents_section(prd: str, section: str) -> str:
    text = prd or ""
    m = re.search(r"(?im)^##\s+(?:\d+[\.\)]\s*)?(?:ai\s+)?(?:kpi\s+)?agents?\b", text)
    if m:
        rest = text[m.end() :]
        nxt = re.search(r"(?m)^##\s+\S", rest)
        end = m.end() + (nxt.start() if nxt else len(rest))
        return text[: m.start()].rstrip() + "\n\n" + section + "\n" + text[end:].lstrip()
    m = re.search(r"(?im)^##\s+(?:\d+[\.\)]\s*)?(functional requirements|non-functional requirements)\b", text)
    if m:
        return text[: m.start()].rstrip() + "\n\n" + section + "\n" + text[m.start() :]
    return text.rstrip() + "\n\n" + section


def ensure_agents_section(prd: str, requirement: str = "") -> str:
    """Write the AI Agents section from named agents, or from Dashboard KPIs when none were named."""
    text = prd or ""
    if not text.strip():
        return text
    if is_ecommerce_storefront_prompt(requirement, ""):
        return text
    named = declared_agents(requirement, "")
    if not named and has_agents_section(text):
        return text
    specs = derive_agent_specs(None, requirement=requirement, prd=text)
    if not specs:
        return text
    section = render_agents_prd_section(specs)
    if named or not has_agents_section(text):
        return _upsert_agents_section(text, section)
    return text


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
                    # LLM kpiRows sometimes carry chart titles or agent sentences; neither is a KPI.
                    if re.search(r"\b(agents?|trend)\b|^(line|bar|donut|pie)\s+chart\b", str(item["label"]), re.I):
                        continue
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
    """Ordered AgentSpec dicts — named agents from the prompt, otherwise one per Dashboard KPI."""
    named = [] if labels is not None else declared_agents(requirement, prd)
    if named:
        return _specs_from_named_agents(named)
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
                "named": False,
            }
        )
    return specs


def _focus_label(name: str, purpose: str) -> str:
    blob = f"{name} {purpose}".lower()
    if re.search(r"insufficient|available stock|below reorder|low stock|shortage|out of stock", blob):
        return "Insufficient Stock"
    if re.search(r"purchase order|\bpo\b|arriv\w* late|late|delay", blob) and re.search(
        r"supplier|vendor|purchase|order|late|delay", blob
    ):
        return "Late Purchase Orders"
    if re.search(r"high.?risk", blob):
        return "High Risk Materials"
    words = [w for w in re.findall(r"[A-Za-z0-9]+", purpose or "") if w.lower() not in _STOP_WORDS]
    if words:
        return " ".join(w.capitalize() for w in words[:4])
    return _core_title(name)


_KIND_FOCUS = {
    "stock": "Insufficient Stock",
    "late": "Late Purchase Orders",
    "risk": "High Risk Materials",
}
_KIND_OBJECTIVE = {
    "stock": "Detects materials whose available stock is below the reorder level.",
    "late": "Discovers open purchase orders and long lead-time items that may arrive late.",
    "risk": "Classifies high-risk materials and identifies the affected production orders.",
}
# Canonical responsibility text used to select rows, so the mask never depends on name wording.
_KIND_BLOB = {
    "stock": "insufficient available stock below reorder",
    "late": "open purchase order may arrive late",
    "risk": "high risk material affected production orders",
}


def _name_kind(name: str) -> str:
    low = _core_title(name).lower()
    if re.search(r"inventor|stock|warehouse|replenish|availab", low):
        return "stock"
    if re.search(r"supplier|vendor|procure|purchas|deliver|logistic|shipment|\bpo\b", low):
        return "late"
    if re.search(r"risk|quality|complian|production|exposure", low):
        return "risk"
    return "generic"


def _assign_agent_kinds(named: List[Dict[str, str]]) -> List[str]:
    """One finding type per agent: responsibility first, then name; never two identical screens."""
    kinds: List[str] = []
    for agent in named:
        name, purpose = agent.get("name") or "", agent.get("purpose") or ""
        kind = _named_kind(purpose) if purpose else "generic"
        if kind == "generic":
            kind = _name_kind(name)
        kinds.append(kind)
    used: set = set()
    out: List[str] = []
    for agent, kind in zip(named, kinds):
        if kind != "generic" and kind not in used:
            used.add(kind)
            out.append(kind)
            continue
        free = next((k for k in ("stock", "late", "risk") if k not in used and k not in kinds), None)
        if free and not (agent.get("purpose") or "").strip():
            used.add(free)
            out.append(free)
        else:
            out.append("generic")
    return out


def _specs_from_named_agents(named: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    used_ids: set = set()
    total = len(named)
    kinds = _assign_agent_kinds(named)
    for i, agent in enumerate(named, start=1):
        name = _title_agent_name(agent.get("name") or f"Agent {i}")
        purpose = (agent.get("purpose") or "").strip()
        kind = kinds[i - 1]
        focus = _KIND_FOCUS.get(kind) or _focus_label(name, purpose)
        sid = slugify(_core_title(name))
        base_id = sid
        n = 2
        while sid in used_ids:
            sid = f"{base_id}_{n}"
            n += 1
        used_ids.add(sid)
        specs.append(
            {
                "id": sid,
                "order": i,
                "total": total,
                "name": name,
                "core": _core_title(name),
                "badge": f"Agent {i}",
                "pageId": f"{AGENT_PAGE_PREFIX}{sid}",
                "path": f"/agents/{sid.replace('_', '-')}",
                "eventId": f"{AGENT_EVENT_PREFIX}{i}_{sid}",
                "kpi": {
                    "label": focus,
                    "valueKey": slugify(focus),
                    "sourcePageId": "dashboard",
                    "dataKey": "",
                },
                "objective": (
                    f"{purpose[:1].upper()}{purpose[1:]}." if purpose
                    else _KIND_OBJECTIVE.get(kind) or f"{name} reviews {focus.lower()} in the uploaded records."
                ),
                "named": True,
                "findingKind": kind,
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


# KPI intent → useful cards + charts (instead of generic Avg/Peak for every agent)
INTENT_MONEY = "money"
INTENT_RATE = "rate"
INTENT_COUNT = "count"
INTENT_AVERAGE = "average"

_ENTITY_DIM = re.compile(
    r"plant|warehouse|vendor_name|vendor|supplier_name|supplier|carrier|hub|region|department|team|"
    r"location|site|store|branch|city|origin|destination|customer(?!_name)",
    re.I,
)
# Prefer aggregate entities over raw name columns when both exist
_NAME_DIM = re.compile(r"(^|_)name$|item_name|product_name|customer_name|vendor_name", re.I)
_SHARE_DIM = re.compile(
    r"category|segment|status|priority|type|risk|class|grade|channel|product_line|sku_group",
    re.I,
)
_FLAG_DIM = re.compile(r"flag|yes_?no|boolean|is_|has_|_yn$", re.I)
_CONDITION_KPI = re.compile(
    r"\b(below|under|over|above|short(?:age)?|high.?risk|open|at.?risk|delayed|late|"
    r"breach(?:es|ed)?|stockout|slow.?mov|out.?of.?stock)\b",
    re.I,
)


def _kpi_intent(label: str, value_key: str, measure: str) -> str:
    blob = f"{label} {value_key} {measure}".lower()
    # Condition / entity counts only — not summable incident totals like "Stockout Incidents"
    if re.search(
        r"\b(items? below|below reorder|under reorder|high[- ]risk (?:vendors?|suppliers?|skus?)|"
        r"number of|count of|open (?:tickets?|orders?|cases?)|slow[- ]mov(?:ing)?(?: items?)?|"
        r"at[- ]risk orders?)\b",
        blob,
    ) and not re.search(r"\b(rate|pct|percent|%|average|avg|mean)\b", blob):
        return INTENT_COUNT
    if re.search(r"\b(rate|pct|percent|%|ratio|yield|oee)\b", blob) or (
        measure and re.search(r"pct|percent|rate", measure, re.I)
    ):
        return INTENT_RATE
    if re.search(r"\b(avg|average|mean|aging|days of|lead time|delay|cover|mttr|mtbf)\b", blob) or (
        measure and _RATE_FIELD.search(measure) and not re.search(r"spend|value|amount|revenue|cost(?!_per)", measure, re.I)
    ):
        if not re.search(r"\b(total|sum|spend|value|revenue|freight|order value|incidents?)\b", blob):
            return INTENT_AVERAGE
    if re.search(r"\b(spend|value|revenue|sales|amount|cost|freight|inventory value|incidents?)\b", blob) or (
        measure and re.search(r"spend|value|amount|revenue|cost|freight|inr|usd|incident", measure, re.I)
    ):
        return INTENT_MONEY
    if measure and _RATE_FIELD.search(measure):
        return INTENT_AVERAGE
    return INTENT_MONEY if measure else INTENT_COUNT


def _condition_mask(label: str, rows: List[Dict[str, Any]]) -> List[bool]:
    """Row-level True when the KPI is a condition count (below reorder, high risk, open, …)."""
    lab = (label or "").lower()
    if not rows:
        return []
    fields = list(rows[0].keys())

    def col(*names: str) -> str:
        return _find_col(fields, *names)

    def stock_short() -> Optional[List[bool]]:
        on_hand = col("quantity_on_hand", "stock_qty", "available_stock", "on_hand", "qty")
        reorder = col("reorder_point", "reorder_level", "min_stock", "reorder")
        if on_hand and reorder:
            return [(_num(r.get(on_hand)) or 0) < (_num(r.get(reorder)) or 0) for r in rows]
        return None

    def long_lead() -> Optional[List[bool]]:
        lead = col("lead_time_days", "lead_time")
        if not lead:
            return None
        nums = [v for v in (_num(r.get(lead)) for r in rows) if v is not None]
        if not nums:
            return None
        # A lead time of 10+ days is late when the sheet also has shorter replenishment.
        if max(nums) >= 10 and min(nums) < 10:
            return [(_num(r.get(lead)) or 0) >= 10 for r in rows]
        ordered = sorted(nums)
        median = ordered[len(ordered) // 2]
        return [(_num(r.get(lead)) or 0) > median for r in rows]

    # Named-agent responsibilities are checked before the generic KPI phrases.
    if re.search(r"high.?risk", lab):
        risk = col("shortage_risk", "risk_level", "delay_risk")
        if risk:
            return ["high" in str(r.get(risk) or "").lower() for r in rows]
        short = stock_short()
        lead = col("lead_time_days", "lead_time")
        if short or lead:
            long_mask = [(_num(r.get(lead)) or 0) >= 14 for r in rows] if lead else [False] * len(rows)
            short_mask = short or [False] * len(rows)
            return [a or b for a, b in zip(short_mask, long_mask)]
    if re.search(r"insufficient|available stock|low stock|below|under|reorder|short", lab):
        short = stock_short()
        if short is not None:
            return short
        cover = col("days_of_cover")
        if cover:
            return [(_num(r.get(cover)) or 0) < 14 for r in rows]
    if re.search(r"late|delay|arriv|purchase order|\bpo\b", lab) and not re.search(r"average|avg|mean|rate", lab):
        delay_days = col("delay_days")
        if delay_days:
            status = col("po_status", "order_status")
            return [
                (_num(r.get(delay_days)) or 0) > 0
                and (not status or str(r.get(status) or "").lower() not in ("closed", "received", "cancelled", "canceled"))
                for r in rows
            ]
        status = col("po_status", "order_status")
        if status:
            hits = [
                any(w in str(r.get(status) or "").lower() for w in ("late", "delayed", "overdue", "at risk"))
                for r in rows
            ]
            if any(hits):
                return hits
        late = col("late_deliveries", "orders_delayed")
        if late:
            return [(_num(r.get(late)) or 0) > 0 for r in rows]
        derived = long_lead()
        if derived is not None:
            return derived

    if re.search(r"below|under|reorder|short", lab):
        short = stock_short()
        if short is not None:
            return short
    if re.search(r"high.?risk", lab):
        risk = col("risk_level", "delay_risk", "shortage_risk")
        if risk:
            return ["high" in str(r.get(risk) or "").lower() for r in rows]
    if re.search(r"\bopen\b", lab):
        status = col("status", "ticket_status", "order_status")
        if status:
            return [
                str(r.get(status) or "").lower() in ("open", "in progress", "pending", "new", "active")
                for r in rows
            ]
    if re.search(r"slow.?mov", lab):
        slow = col("slow_moving")
        if slow:
            return [str(r.get(slow) or "").lower() in ("yes", "true", "1", "y") for r in rows]
        days = col("days_since_last_movement", "days_idle")
        if days:
            return [(_num(r.get(days)) or 0) > 90 for r in rows]
    if re.search(r"stockout", lab):
        so = col("stockout_incidents", "stockouts")
        if so:
            return [(_num(r.get(so)) or 0) > 0 for r in rows]
    if re.search(r"delay|late|at.?risk", lab) and not re.search(r"average|avg|mean|rate", lab):
        risk = col("delay_risk")
        if risk:
            return ["high" in str(r.get(risk) or "").lower() for r in rows]
    return [True] * len(rows)  # fallback: all rows (caller still uses count)


def _named_kind(blob: str) -> str:
    low = (blob or "").lower()
    if re.search(r"high.?risk|production order", low):
        return "risk"
    if re.search(r"late|delay|purchase order|arriv", low):
        return "late"
    if re.search(r"insufficient|available stock|reorder|low stock|shortage", low):
        return "stock"
    return "generic"


def _stock_pair(rows: List[Dict[str, Any]]) -> Tuple[str, str]:
    if not rows:
        return "", ""
    fields = list(rows[0].keys())
    return (
        _find_col(fields, "quantity_on_hand", "stock_qty", "on_hand", "qty"),
        _find_col(fields, "reorder_point", "reorder_level", "min_stock", "reorder"),
    )


def _shortage_units(row: Dict[str, Any], on_hand: str, reorder: str) -> float:
    return max(0.0, (_num(row.get(reorder)) or 0) - (_num(row.get(on_hand)) or 0))


def _dim_cardinality(rows: List[Dict[str, Any]], dim: str) -> int:
    return len({str(r.get(dim) or "").strip() for r in rows if r.get(dim) not in (None, "")})


def _score_dimension(dim: str, rows: List[Dict[str, Any]], *, prefer: str) -> float:
    """Higher = better. prefer is 'entity' (bar) or 'share' (donut)."""
    if not dim or _FLAG_DIM.search(dim):
        return -100.0
    n = _dim_cardinality(rows, dim)
    if n < 2:
        return -50.0
    score = 0.0
    if prefer == "entity":
        if _ENTITY_DIM.search(dim):
            score += 40
        if _SHARE_DIM.search(dim):
            score += 10
        # prefer 3–12 buckets for bars
        if 3 <= n <= 12:
            score += 25
        elif n <= 20:
            score += 10
        else:
            score -= 20
    else:  # share / donut
        if _SHARE_DIM.search(dim):
            score += 40
        if _ENTITY_DIM.search(dim):
            score += 8
        if 3 <= n <= 8:
            score += 25
        elif n == 2:
            # binary dims only if not Yes/No-ish values
            vals = {str(r.get(dim) or "").strip().lower() for r in rows[:80]}
            if vals <= {"yes", "no", "y", "n", "true", "false", "0", "1"}:
                score -= 40
            else:
                score += 5
        elif n > 12:
            score -= 30
    # high-cardinality name fields are terrible donuts / noisy bars
    if re.search(r"name|sku|item|product(?!_line)|description", dim, re.I) and n > 8:
        score -= 35
    if _NAME_DIM.search(dim) and prefer == "entity":
        score -= 8  # prefer plant/region/hub over raw names when scores are close
    return score


def _dimension_hint_boost(dim: str, hint: str) -> float:
    blob = (hint or "").lower()
    name = (dim or "").lower()
    if not blob or not name:
        return 0.0
    if re.search(r"supplier|vendor|purchase|late|delay", blob) and re.search(r"supplier|vendor|carrier", name):
        return 45.0
    if re.search(r"stock|inventory|warehouse|material|shortage", blob) and re.search(r"warehouse|plant|category|material", name):
        return 24.0
    if re.search(r"risk|production", blob) and re.search(r"category|production_status|warehouse", name):
        return 28.0
    if re.search(r"risk|production", blob) and re.search(r"po_status|po_number", name):
        return -20.0
    tokens = [t for t in re.findall(r"[a-z]{4,}", blob) if t not in {"agent", "detect", "classifies", "identifies"}]
    if any(t in name for t in tokens):
        return 12.0
    return 0.0


def _pick_dimensions(
    rows: List[Dict[str, Any]], cats: List[str], *, order: int = 1, hint: str = ""
) -> Tuple[str, str]:
    """Return (entity_dim for bar, share_dim for donut)."""
    if not cats:
        return "", ""
    def entity_score(c: str) -> float:
        return _score_dimension(c, rows, prefer="entity") + _dimension_hint_boost(c, hint)

    def share_score(c: str) -> float:
        return _score_dimension(c, rows, prefer="share") + _dimension_hint_boost(c, hint)

    entity_ranked = sorted(cats, key=lambda c: -entity_score(c))
    share_ranked = sorted(cats, key=lambda c: -share_score(c))
    # Named agents keep the dimension that matches the responsibility.
    # KPI agents rotate when the top two scores are close, so screens are not identical.
    if not hint and len(entity_ranked) > 1 and order > 1:
        s0 = entity_score(entity_ranked[0])
        s1 = entity_score(entity_ranked[1])
        if s0 - s1 <= 8:
            entity_ranked = entity_ranked[1:] + entity_ranked[:1]
    dim1 = entity_ranked[0] if entity_ranked and _score_dimension(entity_ranked[0], rows, prefer="entity") > -20 else ""
    dim2 = ""
    for c in share_ranked:
        if c != dim1 and _score_dimension(c, rows, prefer="share") > -20:
            dim2 = c
            break
    if not dim2 and len(cats) > 1:
        dim2 = next((c for c in cats if c != dim1), "")
    return dim1, dim2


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


def _group_count(rows: List[Dict[str, Any]], dim: str, mask: List[bool], *, limit: int = 10) -> List[Dict[str, Any]]:
    counts: Dict[str, int] = defaultdict(int)
    for r, ok in zip(rows, mask):
        if not ok:
            continue
        key = str(r.get(dim) if r.get(dim) not in (None, "") else "Unknown").strip()
        counts[key] += 1
    items = [{"name": k, "value": float(v)} for k, v in counts.items() if v > 0]
    items.sort(key=lambda it: -it["value"])
    return items[:limit]


def _trend_count(rows: List[Dict[str, Any]], time_field: str, mask: List[bool]) -> List[Dict[str, Any]]:
    counts: Dict[str, int] = defaultdict(int)
    labels: Dict[str, str] = {}
    for r, ok in zip(rows, mask):
        if not ok or r.get(time_field) in (None, ""):
            continue
        sk, lab = _time_bucket(r.get(time_field))
        counts[sk] += 1
        labels[sk] = lab
    out = [{"period": labels[sk], "value": float(counts[sk])} for sk in sorted(counts)]
    return out[-24:] if len(out) >= 2 else out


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
        self.intent = INTENT_MONEY
        self.mask: List[bool] = []
        self.dim1 = ""
        self.dim2 = ""
        self.time = ""
        self.cards: List[Dict[str, Any]] = []
        self.kpi_bundle: Dict[str, Any] = {}
        self.blocks: List[Dict[str, Any]] = []
        self.data: Dict[str, Any] = {}
        self.charts_meta: List[Dict[str, str]] = []
        self.finding_kind = ""
        self.reasons: List[str] = []
        self.summary = ""

    # stage: bind --------------------------------------------------------------
    def _focus_blob(self) -> str:
        kpi = self.spec["kpi"]
        return " ".join(
            str(x)
            for x in (
                self.spec.get("name"),
                self.spec.get("objective"),
                kpi.get("label"),
                kpi.get("valueKey"),
            )
            if x
        )

    def bind(self) -> str:
        kpi = self.spec["kpi"]
        named = bool(self.spec.get("named"))
        blob = self._focus_blob() if named else kpi["label"]
        if self.rows:
            self.measure = _pick_measure(blob, kpi["valueKey"], self.rows, self.roles)
            kind = (self.spec.get("findingKind") or _named_kind(blob)) if named else ""
            if kind in _KIND_BLOB:
                self.finding_kind = kind
                self.mask = _condition_mask(_KIND_BLOB[kind], self.rows)
                self.intent = INTENT_COUNT
                self.mode = "sum"
                self.reasons = self._risk_reasons() if kind == "risk" else []
            else:
                if named:
                    self.finding_kind = "generic"
                self.intent = _kpi_intent(kpi["label"], kpi["valueKey"], self.measure)
                if self.intent == INTENT_COUNT:
                    self.mask = _condition_mask(kpi["label"], self.rows)
                    self.mode = "sum"  # charts use counts
                    self.measure = self.measure  # may still help labels; aggregation uses mask
                elif self.intent in (INTENT_RATE, INTENT_AVERAGE):
                    self.mode = "mean"
                else:
                    self.mode = _agg_mode(self.measure, kpi["label"])
            cats = list(self.roles["categorical"])
            self.dim1, self.dim2 = _pick_dimensions(
                self.rows, cats, order=int(self.spec["order"]), hint=blob if named else ""
            )
            self.time = self.roles["time"][0] if self.roles["time"] else ""
        bits = [b for b in (self.intent, self.measure, self.dim1, self.dim2, self.time) if b]
        if named:
            return "Bound to " + ", ".join(bits) if bits else "No matching columns — using the agent responsibility"
        return "Bound to " + ", ".join(bits) if bits else "No row-level columns — using Dashboard values"

    def _dashboard_value(self) -> Any:
        kpi = self.spec["kpi"]
        bag = _bag(self.defn)
        for key in (kpi.get("dataKey"), f"kpis_{kpi.get('sourcePageId', 'dashboard')}", "kpis_dashboard"):
            bundle = bag.get(key) if key else None
            if isinstance(bundle, dict) and kpi["valueKey"] in bundle:
                val = bundle[kpi["valueKey"]]
                if val not in (None, "", "—"):
                    return val
        flat = bag.get(kpi["valueKey"])
        if isinstance(flat, (str, int, float)) and flat not in ("", "—"):
            return flat
        return None

    def _recompute_primary(self) -> Any:
        """When Dashboard value is missing, derive a primary from rows + intent."""
        if not self.rows:
            return "—"
        kpi = self.spec["kpi"]
        pct = self.intent == INTENT_RATE
        prefix = "₹" if self.intent == INTENT_MONEY and self.measure and "inr" in self.measure.lower() else ""
        if self.intent == INTENT_COUNT and self.mask:
            return f"{sum(1 for ok in self.mask if ok):,}"
        if self.measure:
            nums = [v for v in (_num(r.get(self.measure)) for r in self.rows) if v is not None]
            if not nums:
                return "—"
            if self.intent in (INTENT_RATE, INTENT_AVERAGE):
                return _fmt_number(sum(nums) / len(nums), pct=pct)
            total = sum(nums)
            return _fmt_money(total, prefix) if prefix else _fmt_number(total, pct=False)
        return f"{len(self.rows):,}"

    # stage: cards -------------------------------------------------------------
    def build_cards(self) -> str:
        spec = self.spec
        kpi = spec["kpi"]
        sid = spec["id"]
        if spec.get("named") and self.rows and self.mask and self.finding_kind in _KIND_BLOB:
            return self._build_named_cards()
        dash_value = None if spec.get("named") else self._dashboard_value()
        if dash_value in (None, "", "—"):
            dash_value = self._recompute_primary()
        pk = f"{sid}_primary"
        cards = [{"label": kpi["label"], "valueKey": pk, "color": "primary"}]
        bundle: Dict[str, Any] = {pk: dash_value}

        pct = self.intent == INTENT_RATE or bool(
            re.search(r"pct|percent|rate|ratio|%", f"{self.measure} {kpi['label']}", re.I)
        )
        cur = re.match(r"^\s*([₹$€£])", str(dash_value))
        prefix = cur.group(1) if cur else ("" if not (self.measure and "inr" in self.measure.lower()) else "₹")

        def fmt(v: float) -> str:
            if pct:
                return _fmt_number(v, pct=True)
            if prefix:
                return _fmt_money(v, prefix)
            if self.intent == INTENT_MONEY and self.measure and re.search(r"inr", self.measure, re.I):
                return _fmt_money(v, "₹")
            return _fmt_number(v, pct=False)

        # Intent-specific supporting cards (never clone the primary as Avg of the same thing)
        if self.intent == INTENT_COUNT and self.rows and self.mask:
            hit = sum(1 for ok in self.mask if ok)
            pct_share = 100.0 * hit / max(1, len(self.rows))
            cards.append({"label": "% of Records", "valueKey": f"{sid}_share", "color": "info"})
            bundle[f"{sid}_share"] = _fmt_number(pct_share, pct=True)
            if self.dim1:
                top = _group_count(self.rows, self.dim1, self.mask, limit=1)
                if top:
                    cards.append(
                        {"label": f"Top {_humanize(self.dim1)}", "valueKey": f"{sid}_top", "color": "warning"}
                    )
                    bundle[f"{sid}_top"] = top[0]["name"]
            if spec.get("named") and re.search(r"production", self._focus_blob(), re.I):
                prod = next((f for f in self.rows[0] if "production" in f.lower()), "")
                if prod:
                    affected = {
                        str(r.get(prod)).strip()
                        for r, ok in zip(self.rows, self.mask)
                        if ok and str(r.get(prod) or "").strip()
                    }
                    cards = cards[:2] + [
                        {"label": "Affected Production Orders", "valueKey": f"{sid}_orders", "color": "warning"}
                    ]
                    bundle[f"{sid}_orders"] = f"{len(affected):,}"
        elif self.intent == INTENT_RATE and self.rows and self.measure and self.dim1:
            grp = _group(self.rows, self.dim1, self.measure, "mean", limit=50)
            if len(grp) >= 2:
                # Higher is better for on-time / yield / satisfaction; lower is better for defect / empty / return / breach
                lower_better = bool(
                    re.search(
                        r"defect|empty|return|breach|fail|delay|downtime|scrap|reject|risk|late",
                        f"{kpi['label']} {self.measure}",
                        re.I,
                    )
                )
                best, worst = (grp[-1], grp[0]) if lower_better else (grp[0], grp[-1])
                cards.append(
                    {"label": f"Best {_humanize(self.dim1)}", "valueKey": f"{sid}_best", "color": "success"}
                )
                bundle[f"{sid}_best"] = f"{best['name']} ({_fmt_number(best['value'], pct=True)})"
                cards.append(
                    {"label": f"Worst {_humanize(self.dim1)}", "valueKey": f"{sid}_worst", "color": "warning"}
                )
                bundle[f"{sid}_worst"] = f"{worst['name']} ({_fmt_number(worst['value'], pct=True)})"
            elif grp:
                cards.append(
                    {"label": f"Top {_humanize(self.dim1)}", "valueKey": f"{sid}_top", "color": "success"}
                )
                bundle[f"{sid}_top"] = grp[0]["name"]
        elif self.intent == INTENT_AVERAGE and self.rows and self.measure:
            nums = [v for v in (_num(r.get(self.measure)) for r in self.rows) if v is not None]
            if nums:
                # Peak of the metric (not a duplicate of the average primary)
                cards.append({"label": f"Peak {_humanize(self.measure)}", "valueKey": f"{sid}_peak", "color": "warning"})
                bundle[f"{sid}_peak"] = fmt(max(nums))
            if self.dim1:
                # For averages, "worst" is usually the highest (delay, aging) — show top by mean
                grp = _group(self.rows, self.dim1, self.measure, "mean", limit=1)
                if grp:
                    cards.append(
                        {"label": f"Highest {_humanize(self.dim1)}", "valueKey": f"{sid}_top", "color": "info"}
                    )
                    bundle[f"{sid}_top"] = f"{grp[0]['name']} ({fmt(grp[0]['value'])})"
        elif self.intent == INTENT_MONEY and self.rows and self.measure:
            if self.dim1:
                grp = _group(self.rows, self.dim1, self.measure, "sum", limit=1)
                if grp:
                    cards.append(
                        {"label": f"Top {_humanize(self.dim1)}", "valueKey": f"{sid}_top", "color": "success"}
                    )
                    bundle[f"{sid}_top"] = grp[0]["name"]
            if self.dim2 and len(cards) < 3:
                share = _group(self.rows, self.dim2, self.measure, "sum", limit=20)
                total = sum(g["value"] for g in share) or 1.0
                if share:
                    pct_top = 100.0 * share[0]["value"] / total
                    cards.append(
                        {
                            "label": f"Top {_humanize(self.dim2)} Share",
                            "valueKey": f"{sid}_share",
                            "color": "info",
                        }
                    )
                    bundle[f"{sid}_share"] = f"{share[0]['name']} ({_fmt_number(pct_top, pct=True)})"

        if len(cards) < 3 and self.rows:
            cards.append({"label": "Records Analysed", "valueKey": f"{sid}_records", "color": "info"})
            bundle[f"{sid}_records"] = f"{len(self.rows):,}"
        if len(cards) < 2:
            cards.append({"label": "Agent Status", "valueKey": f"{sid}_status", "color": "success"})
            bundle[f"{sid}_status"] = "Active"
        self.cards = cards[:3]
        self.kpi_bundle = {k: v for k, v in bundle.items() if k in {c["valueKey"] for c in self.cards}}
        return f"{len(self.cards)} KPI cards computed"

    def _hit_rows(self) -> List[Dict[str, Any]]:
        if not self.rows:
            return []
        mask = self.mask if self.mask and len(self.mask) == len(self.rows) else [True] * len(self.rows)
        return [r for r, ok in zip(self.rows, mask) if ok]

    def _risk_reasons(self) -> List[str]:
        if not self.rows:
            return []
        fields = list(self.rows[0].keys())
        risk = _find_col(fields, "shortage_risk", "risk_level", "delay_risk")
        on_hand, reorder = _stock_pair(self.rows)
        lead = _find_col(fields, "lead_time_days", "lead_time")
        reasons = []
        for row in self.rows:
            if risk:
                reasons.append("High" if "high" in str(row.get(risk) or "").lower() else str(row.get(risk) or "Low"))
                continue
            short = bool(on_hand and reorder and (_num(row.get(on_hand)) or 0) < (_num(row.get(reorder)) or 0))
            long_lead = bool(lead and (_num(row.get(lead)) or 0) >= 14)
            if short and long_lead:
                reasons.append("Short stock and long lead time")
            elif short:
                reasons.append("Below reorder")
            elif long_lead:
                reasons.append("Long lead time")
            else:
                reasons.append("Normal")
        return reasons

    # Shared helpers for named-agent findings -----------------------------------
    def _fields(self) -> List[str]:
        return list(self.rows[0].keys()) if self.rows else []

    def _name_col(self) -> str:
        return _find_col(self._fields(), "material", "item_name", "product", "sku", "item_id")

    def _currency(self) -> str:
        return "₹" if any("inr" in f.lower() for f in self._fields()) else ""

    def _row_value(self, row: Dict[str, Any]) -> Optional[float]:
        """Stock value of a row: inventory value column, else on-hand × unit cost."""
        fields = self._fields()
        vcol = _find_col(fields, "inventory_value_inr", "inventory_value", "stock_value")
        if vcol:
            return _num(row.get(vcol))
        cost = _find_col(fields, "unit_cost_inr", "unit_cost", "unit_price", "cost_per_unit")
        on_hand, _ = _stock_pair(self.rows)
        if cost and on_hand:
            return (_num(row.get(cost)) or 0) * (_num(row.get(on_hand)) or 0)
        return None

    def _lead_threshold(self, lead: str) -> Tuple[float, str]:
        nums = [v for v in (_num(r.get(lead)) for r in self.rows) if v is not None]
        if nums and max(nums) >= 10 and min(nums) < 10:
            return 10.0, "10+ days"
        median = sorted(nums)[len(nums) // 2] if nums else 0
        return float(median), f"more than {_fmt_number(median)} days"

    def _build_named_cards(self) -> str:
        sid = self.spec["id"]
        hits = self._hit_rows()
        fields = self._fields()
        total = len(self.rows)
        name_col = self._name_col()
        cur = self._currency()
        cards: List[Dict[str, Any]] = []
        bundle: Dict[str, Any] = {}
        kind = self.finding_kind

        def card(key: str, label: str, value: Any, color: str) -> None:
            cards.append({"label": label, "valueKey": f"{sid}_{key}", "color": color})
            bundle[f"{sid}_{key}"] = value

        if kind == "stock":
            on_hand, reorder = _stock_pair(self.rows)
            cost = _find_col(fields, "unit_cost_inr", "unit_cost", "unit_price", "cost_per_unit")
            short = [(r, _shortage_units(r, on_hand, reorder)) for r in hits] if on_hand and reorder else [(r, 0.0) for r in hits]
            units = sum(s for _, s in short)
            card("primary", "Materials Below Reorder", f"{len(hits):,} of {total:,}", "error")
            card("units", "Units Short", _fmt_number(units), "warning")
            if cost:
                spend = sum(s * (_num(r.get(cost)) or 0) for r, s in short)
                card("cost", "Reorder Cost to Close Gap", _fmt_money(spend, cur), "info")
            elif on_hand and reorder and hits:
                cover = [100.0 * (_num(r.get(on_hand)) or 0) / max(1.0, _num(r.get(reorder)) or 1) for r in hits]
                card("cover", "Stock Cover of Reorder Level", _fmt_number(sum(cover) / len(cover), pct=True), "info")
            worst = max(short, key=lambda x: x[1]) if short else None
            if worst and worst[1] > 0:
                card("gap", "Biggest Shortfall", f"{worst[0].get(name_col) or '—'} ({_fmt_number(worst[1])} units)", "primary")
            self.summary = (
                f"{len(hits)} of {total} materials are below their reorder level — {_fmt_number(units)} units short in total."
                + (f" Biggest gap: {worst[0].get(name_col)} ({_fmt_number(worst[1])} units)." if worst and worst[1] > 0 else "")
                if hits
                else "All materials are at or above their reorder level."
            )
        elif kind == "late":
            delay = _find_col(fields, "delay_days")
            lead = delay or _find_col(fields, "lead_time_days", "lead_time")
            derived = not _find_col(fields, "delay_days", "po_number", "po_status", "late_deliveries")
            noun = "Long Lead Time Items" if derived else "Late Purchase Orders"
            unit = "Delay" if delay else "Lead Time"
            nums = [v for v in (_num(r.get(lead)) for r in hits) if v is not None] if lead else []
            avg = sum(nums) / len(nums) if nums else 0
            card("primary", noun, f"{len(hits):,}", "warning")
            card("avg", f"Average {unit}", f"{avg:.1f} days" if nums else "—", "info")
            worst = max(hits, key=lambda r: _num(r.get(lead)) or 0) if hits and lead else None
            if worst is not None:
                card("top", f"Longest {unit}", f"{worst.get(name_col) or '—'} ({_fmt_number(_num(worst.get(lead)) or 0)} days)", "error")
            group = _find_col(fields, "supplier", "vendor_name", "vendor") or _find_col(fields, "warehouse", "plant")
            if group:
                affected = {str(r.get(group)) for r in hits if r.get(group) not in (None, "")}
                card("groups", f"{_humanize(group)}s Affected", f"{len(affected):,}", "primary")
            else:
                card("share", "Share of Materials", _fmt_number(100.0 * len(hits) / max(1, total), pct=True), "primary")
            if derived and lead:
                _, rule = self._lead_threshold(lead)
                self.summary = (
                    f"{len(hits)} materials have a replenishment lead time of {rule} (average {avg:.1f} days) and may arrive late."
                    + (f" Longest: {worst.get(name_col)} at {_fmt_number(_num(worst.get(lead)) or 0)} days." if worst is not None else "")
                )
            else:
                self.summary = (
                    f"{len(hits)} open purchase orders may arrive late"
                    + (f" (average {unit.lower()} {avg:.1f} days)." if nums else ".")
                    + (f" Most at risk: {worst.get(name_col)}." if worst is not None else "")
                )
        else:
            on_hand, reorder = _stock_pair(self.rows)
            lead = _find_col(fields, "lead_time_days", "lead_time")
            prod = _find_col(fields, "production_order", "production_orders")
            category = _find_col(fields, "category")

            def is_short(r: Dict[str, Any]) -> bool:
                return bool(on_hand and reorder and (_num(r.get(on_hand)) or 0) < (_num(r.get(reorder)) or 0))

            def is_long(r: Dict[str, Any]) -> bool:
                return bool(lead and (_num(r.get(lead)) or 0) >= 14)

            both = sum(1 for r in hits if is_short(r) and is_long(r))
            card("primary", "High Risk Materials", f"{len(hits):,} of {total:,}", "error")
            card("share", "Risk Share", _fmt_number(100.0 * len(hits) / max(1, total), pct=True), "warning")
            values = [v for v in (self._row_value(r) for r in hits) if v is not None]
            if values:
                card("value", "Stock Value at Risk", _fmt_money(sum(values), cur), "info")
            elif on_hand and reorder and lead:
                card("both", "Short Stock + Long Lead", f"{both:,}", "info")
            if prod:
                orders = {str(r.get(prod)) for r in hits if r.get(prod) not in (None, "")}
                card("orders", "Affected Production Orders", f"{len(orders):,}", "primary")
            elif category and hits:
                top = _group(hits, category, "", "sum", limit=1)
                card("cat", "Most Exposed Category", f"{top[0]['name']} ({int(top[0]['value'])})" if top else "—", "primary")
            short_n = sum(1 for r in hits if is_short(r))
            long_n = sum(1 for r in hits if is_long(r))
            parts = []
            if on_hand and reorder:
                parts.append(f"{short_n} below reorder")
            if lead:
                parts.append(f"{long_n} with lead times of 14+ days")
            if on_hand and reorder and lead:
                parts.append(f"{both} with both")
            tail = f" — {', '.join(parts)}." if parts else "."
            impact = ""
            if prod:
                impact = f" {len({str(r.get(prod)) for r in hits if r.get(prod)})} production orders are affected."
            elif values:
                impact = f" Stock value at risk: {_fmt_money(sum(values), cur)}."
            self.summary = f"{len(hits)} of {total} materials are high risk{tail}{impact}"

        self.cards = cards[:4]
        self.kpi_bundle = bundle
        return f"{len(self.cards)} finding cards computed"

    # stage: charts ------------------------------------------------------------
    def build_charts(self) -> str:
        spec = self.spec
        if spec.get("named") and self.rows and self.finding_kind in _KIND_BLOB:
            return self._build_named_charts()
        sid = spec["id"]
        blocks: List[Dict[str, Any]] = []
        data: Dict[str, Any] = {}
        core = spec["kpi"]["label"] if spec.get("named") else spec["core"]
        use_count = self.intent == INTENT_COUNT and self.mask
        series_name = (
            "Count"
            if use_count
            else (_humanize(self.measure) if self.measure else core)
        )

        # Bar — by best entity dimension
        if self.rows and self.dim1:
            if use_count:
                grp = _group_count(self.rows, self.dim1, self.mask, limit=10)
                title = f"{core} by {_humanize(self.dim1)}"
            else:
                grp = _group(self.rows, self.dim1, self.measure, self.mode, limit=10)
                title = f"{core} by {_humanize(self.dim1)}"
            if len(grp) >= 2:
                key = f"agent_{sid}_by_{slugify(self.dim1)}"
                data[key] = grp
                blocks.append(
                    {
                        "type": "barChart",
                        "title": title,
                        "dataKey": key,
                        "xAxisKey": "name",
                        "series": [{"dataKey": "value", "name": series_name}],
                    }
                )
                self.charts_meta.append({"type": "bar", "dimension": self.dim1, "measure": self.measure or "count"})

        # Donut — share dim (money/rate: aggregate measure; count: condition counts; average: record share)
        pie_dim = self.dim2 or self.dim1
        if self.rows and pie_dim:
            if use_count:
                grp2 = _group_count(self.rows, pie_dim, self.mask, limit=8)
                pie_title = f"{core} Share by {_humanize(pie_dim)}"
            elif self.intent == INTENT_AVERAGE:
                # Donut of record volume by dim is more useful than averaging into slices
                grp2 = _group(self.rows, pie_dim, "", "sum", limit=8)
                pie_title = f"Records by {_humanize(pie_dim)}"
            else:
                grp2 = _group(self.rows, pie_dim, self.measure, self.mode, limit=8)
                pie_title = f"{core} Share by {_humanize(pie_dim)}"
            if pie_dim == self.dim1 and len(blocks) >= 1:
                # avoid identical bar+donut when only one good dim exists — try time buckets
                if self.time:
                    if use_count:
                        periods = [
                            {"name": t["period"], "value": t["value"]}
                            for t in _trend_count(self.rows, self.time, self.mask)
                        ]
                    else:
                        periods = [
                            {"name": t["period"], "value": t["value"]}
                            for t in _trend(self.rows, self.time, self.measure, self.mode)
                        ]
                    if 2 <= len(periods) <= 6:
                        pie_dim = self.time
                        grp2 = periods
                        pie_title = f"{core} Share by Period"
            if len([g for g in grp2 if g["value"] > 0]) < 2:
                hint = self._focus_blob() if spec.get("named") else ""
                alts = sorted(
                    [c for c in (self.roles.get("categorical") or []) if c not in (pie_dim, self.dim1)],
                    key=lambda c: -(
                        _score_dimension(c, self.rows, prefer="share") + _dimension_hint_boost(c, hint)
                    ),
                )
                for alt in alts:
                    alt_grp = _group_count(self.rows, alt, self.mask, limit=8) if use_count else _group(
                        self.rows, alt, self.measure, self.mode, limit=8
                    )
                    if len([g for g in alt_grp if g["value"] > 0]) >= 2:
                        pie_dim, grp2 = alt, alt_grp
                        pie_title = f"{core} Share by {_humanize(pie_dim)}"
                        break
            if pie_dim and len([g for g in grp2 if g["value"] > 0]) >= 2:
                # skip if identical to the bar series
                bar_key = f"agent_{sid}_by_{slugify(self.dim1)}" if self.dim1 else ""
                same_as_bar = (
                    pie_dim == self.dim1
                    and bar_key in data
                    and [g["name"] for g in data[bar_key][:5]] == [g["name"] for g in grp2[:5]]
                )
                if not same_as_bar:
                    key = f"agent_{sid}_share_{slugify(pie_dim)}"
                    data[key] = grp2
                    blocks.append({"type": "pieChart", "title": pie_title, "dataKey": key})
                    self.charts_meta.append(
                        {"type": "donut", "dimension": pie_dim, "measure": self.measure or "count"}
                    )

        # Trend line
        if self.rows and self.time:
            if use_count:
                tr = _trend_count(self.rows, self.time, self.mask)
            else:
                tr = _trend(self.rows, self.time, self.measure, self.mode)
            if len(tr) >= 2:
                key = f"agent_{sid}_trend"
                data[key] = tr
                blocks.append(
                    {
                        "type": "lineChart",
                        "title": f"{core} Trend",
                        "dataKey": key,
                        "xAxisKey": "period",
                        "series": [{"dataKey": "value", "name": series_name}],
                    }
                )
                self.charts_meta.append({"type": "line", "dimension": self.time, "measure": self.measure or "count"})

        if not blocks:
            blocks, data = self._borrow_existing_charts()
        table_block, table_data = self._finding_table()
        if table_block:
            blocks.append(table_block)
            data.update(table_data)
        self.blocks = blocks
        self.data = data
        charts = sum(1 for b in blocks if b.get("type") != "dataTable")
        extra = " and a findings table" if table_block else ""
        return f"{charts} charts built{extra}"

    def _period_series(self, value_fn, *, mode: str = "sum") -> List[Dict[str, Any]]:
        if not self.rows or not self.time:
            return []
        sums: Dict[str, float] = defaultdict(float)
        counts: Dict[str, int] = defaultdict(int)
        labels: Dict[str, str] = {}
        for row in self.rows:
            if row.get(self.time) in (None, ""):
                continue
            sk, lab = _time_bucket(row.get(self.time))
            labels[sk] = lab
            counts[sk] += 1
            sums[sk] += float(value_fn(row) or 0)
        out = []
        for sk in sorted(labels):
            val = sums[sk] / counts[sk] if mode == "mean" and counts[sk] else sums[sk]
            out.append({"period": labels[sk], "value": round(val, 2)})
        return out if len(out) >= 2 else []

    def _build_named_charts(self) -> str:
        spec = self.spec
        sid = spec["id"]
        fields = list(self.rows[0].keys())
        kind = self.finding_kind or _named_kind(self._focus_blob())
        blocks: List[Dict[str, Any]] = []
        data: Dict[str, Any] = {}
        hits = self._hit_rows()
        warehouse = _find_col(fields, "warehouse", "plant")
        category = _find_col(fields, "category")
        material = _find_col(fields, "material", "item_name", "sku")
        supplier = _find_col(fields, "supplier", "vendor_name", "vendor")

        def add_bar(title: str, rows: List[Dict[str, Any]], dim: str, measure: str, mode: str, series: str) -> None:
            if not dim or not rows:
                return
            grp = _group(rows, dim, measure, mode, limit=10) if measure else _group(rows, dim, "", "sum", limit=10)
            if len(grp) < 2:
                return
            key = f"agent_{sid}_by_{slugify(dim)}"
            data[key] = grp
            blocks.append({
                "type": "barChart",
                "title": title,
                "dataKey": key,
                "xAxisKey": "name",
                "series": [{"dataKey": "value", "name": series}],
            })
            self.charts_meta.append({"type": "bar", "dimension": dim, "measure": measure or "count"})

        def add_pie(title: str, points: List[Dict[str, Any]], dim: str) -> None:
            if len([p for p in points if p.get("value")]) < 2:
                return
            key = f"agent_{sid}_share_{slugify(dim)}"
            data[key] = points
            blocks.append({"type": "pieChart", "title": title, "dataKey": key})
            self.charts_meta.append({"type": "donut", "dimension": dim, "measure": "value"})

        def add_line(title: str, points: List[Dict[str, Any]], series: str) -> None:
            if len(points) < 2:
                return
            key = f"agent_{sid}_trend"
            data[key] = points
            blocks.append({
                "type": "lineChart",
                "title": title,
                "dataKey": key,
                "xAxisKey": "period",
                "series": [{"dataKey": "value", "name": series}],
            })
            self.charts_meta.append({"type": "line", "dimension": self.time, "measure": series})

        def useful(points: List[Dict[str, Any]]) -> bool:
            vals = [p.get("value") for p in points]
            return len(points) >= 3 and len(set(vals)) > 1

        def add_compare(title: str, rows: List[Dict[str, Any]], dim: str, a: str, b: str, a_name: str, b_name: str) -> None:
            if not (dim and a and b and len(rows) >= 2):
                return
            points = [
                {"name": str(r.get(dim) or "—"), "stock": _num(r.get(a)) or 0, "reorder": _num(r.get(b)) or 0}
                for r in rows[:10]
            ]
            key = f"agent_{sid}_compare_{slugify(dim)}"
            data[key] = points
            blocks.append({
                "type": "barChart",
                "title": title,
                "dataKey": key,
                "xAxisKey": "name",
                "series": [{"dataKey": "stock", "name": a_name}, {"dataKey": "reorder", "name": b_name}],
            })
            self.charts_meta.append({"type": "bar", "dimension": dim, "measure": f"{a} vs {b}"})

        table_block, table_data = self._finding_table()
        if kind == "stock":
            # Layout: side-by-side comparison + share, then the shortage list.
            on_hand, reorder = _stock_pair(self.rows)
            ranked = sorted(hits, key=lambda r: -_shortage_units(r, on_hand, reorder)) if on_hand and reorder else hits
            add_compare("Stock on Hand vs Reorder Level", ranked, material or warehouse, on_hand, reorder, "Stock on hand", "Reorder level")
            share_dim = warehouse or category
            if share_dim and on_hand and reorder:
                enriched = [{**r, "_shortage": _shortage_units(r, on_hand, reorder)} for r in hits]
                add_pie(f"Units Short by {_humanize(share_dim)}", _group(enriched, share_dim, "_shortage", "sum", limit=8), share_dim)
            if table_block:
                blocks.append(table_block)
        elif kind == "late":
            # Layout: full-width lead-time ranking, the late list, then trend + spread.
            delay = _find_col(fields, "delay_days")
            lead = delay or _find_col(fields, "lead_time_days", "lead_time")
            metric = "Delay Days" if delay else "Lead Time (days)"
            dim = material or supplier or warehouse
            if lead and dim:
                ranked = sorted(self.rows, key=lambda r: -(_num(r.get(lead)) or 0))[:12]
                points = [{"name": str(r.get(dim) or "—"), "value": _num(r.get(lead)) or 0} for r in ranked]
                if len(points) >= 2:
                    key = f"agent_{sid}_ranking"
                    data[key] = points
                    blocks.append({
                        "type": "barChart",
                        "title": f"{'Delay' if delay else 'Lead Time'} by {_humanize(dim)}",
                        "dataKey": key,
                        "xAxisKey": "name",
                        "series": [{"dataKey": "value", "name": metric}],
                    })
                    self.charts_meta.append({"type": "bar", "dimension": dim, "measure": lead})
            if table_block:
                blocks.append(table_block)
            if lead:
                trend = self._period_series(lambda r: _num(r.get(lead)) or 0, mode="mean")
                if useful(trend):
                    add_line(f"Average {'Delay' if delay else 'Lead Time'} Trend", trend, metric)
            spread_dim = supplier if supplier and supplier != dim else (warehouse or category)
            if spread_dim:
                add_pie(f"Late Items by {_humanize(spread_dim)}", _group_count(self.rows, spread_dim, self.mask, limit=8), spread_dim)
        else:
            # Layout: three-up risk breakdown, then the risk register.
            reasons = self.reasons or self._risk_reasons()
            reason_rows = [{"risk_reason": reason} for reason, ok in zip(reasons, self.mask) if ok]
            if reason_rows:
                add_pie("Why Materials Are High Risk", _group(reason_rows, "risk_reason", "", "sum", limit=8), "risk_reason")
            add_bar("High Risk Materials by Category", hits, category or warehouse, "", "sum", "Materials")
            value_dim = warehouse if warehouse and category and warehouse != category else ""
            valued = [{**r, "_value": self._row_value(r)} for r in hits]
            if value_dim and any(v.get("_value") for v in valued):
                add_bar(f"Stock Value at Risk by {_humanize(value_dim)}", [v for v in valued if v["_value"] is not None], value_dim, "_value", "sum", "Value at risk")
            if table_block:
                blocks.append(table_block)

        if table_block:
            data.update(table_data)
        self.blocks = blocks
        self.data = data
        charts = sum(1 for b in blocks if b.get("type") != "dataTable")
        return f"{charts} charts built" + (" and a findings table" if table_block else "")

    def _finding_table(self) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        """Affected records for a named agent. KPI agents keep the chart-only screen."""
        if not self.spec.get("named") or not self.rows:
            return None, {}
        mask = self.mask if self.mask and len(self.mask) == len(self.rows) else [True] * len(self.rows)
        picked = [r for r, ok in zip(self.rows, mask) if ok][:40]
        if not picked:
            return None, {}
        fields = list(self.rows[0].keys())
        kind = self.finding_kind or _named_kind(self._focus_blob())
        on_hand, reorder = _stock_pair(self.rows)
        columns: List[str] = []

        def add_alias(*aliases: str) -> None:
            for alias in aliases:
                col = _find_col(fields, alias)
                if col and col not in columns:
                    columns.append(col)
                    return

        def add_each(*aliases: str) -> None:
            for alias in aliases:
                col = _find_col(fields, alias)
                if col and col not in columns:
                    columns.append(col)

        lead = _find_col(fields, "delay_days") or _find_col(fields, "lead_time_days", "lead_time")
        reasons = self.reasons or (self._risk_reasons() if kind == "risk" else [])
        reason_by_id = {id(src): reason for src, reason in zip(self.rows, reasons)}
        severity = {"Short stock and long lead time": 0, "Below reorder": 1, "Long lead time": 2}
        hits = [r for r, ok in zip(self.rows, mask) if ok]
        if kind == "stock" and on_hand and reorder:
            hits.sort(key=lambda r: -_shortage_units(r, on_hand, reorder))
        elif kind == "late" and lead:
            hits.sort(key=lambda r: -(_num(r.get(lead)) or 0))
        elif kind == "risk":
            hits.sort(key=lambda r: severity.get(reason_by_id.get(id(r), ""), 3))
        picked = hits[:40]

        add_each("material", "item_name", "sku", "item_id")
        if kind == "stock":
            add_alias("warehouse", "plant")
            for col in (on_hand, reorder):
                if col and col not in columns:
                    columns.append(col)
        elif kind == "late":
            add_each("supplier", "vendor_name", "po_number", "po_status")
            if lead and lead not in columns:
                columns.append(lead)
            add_alias("warehouse", "plant")
            add_alias("date", "month")
        elif kind == "risk":
            add_alias("category")
            for col in (on_hand, reorder):
                if col and col not in columns:
                    columns.append(col)
            add_each("lead_time_days", "lead_time", "shortage_risk", "risk_level", "production_order", "production_status")
        else:
            for col in (self.measure, self.dim1, self.dim2, self.time):
                if col and col not in columns:
                    columns.append(col)
        columns = columns[:7] or fields[:6]
        sid = self.spec["id"]
        key = f"agent_{sid}_findings"
        rows = []
        for src in picked:
            item = {c: src.get(c, "") for c in columns}
            if kind == "stock" and on_hand and reorder:
                item["shortage_qty"] = _shortage_units(src, on_hand, reorder)
            if kind == "risk":
                item["risk_reason"] = reason_by_id.get(id(src), "")
            rows.append(item)
        if kind == "stock" and on_hand and reorder and "shortage_qty" not in columns:
            columns = columns + ["shortage_qty"]
        if kind == "risk" and "risk_reason" not in columns:
            columns = columns[:2] + ["risk_reason"] + columns[2:]
        titles = {"stock": "Shortage List", "late": "Late Supply Watchlist", "risk": "Risk Register"}
        block = {
            "type": "dataTable",
            "title": titles.get(kind) or f"{self.spec['kpi']['label']} records",
            "dataKey": key,
            "columns": [{"field": c, "header": _humanize(c)} for c in columns],
            "searchable": True,
            "emptyMessage": "No matching records",
        }
        return block, {key: rows}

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
            "label": spec["name"],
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
            "named": bool(spec.get("named")),
            "findingKind": self.finding_kind or None,
            "summary": self.summary or None,
            "intent": self.intent,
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
def _without_agent_kpis(page: Any) -> Any:
    """Agent sentences ('Inventory Agent detects …') are never KPI cards on a regular page."""
    if not isinstance(page, dict):
        return page
    blocks = []
    changed = False
    for block in page.get("blocks") or []:
        if isinstance(block, dict) and block.get("type") == "kpiRow":
            items = block.get("items") or []
            kept = [i for i in items if not (isinstance(i, dict) and re.search(r"\bagents?\b", str(i.get("label") or ""), re.I))]
            if len(kept) != len(items):
                changed = True
                if not kept:
                    continue
                block = {**block, "items": kept}
        blocks.append(block)
    return {**page, "blocks": blocks} if changed else page


def strip_kpi_agents(defn: Dict[str, Any]) -> Dict[str, Any]:
    """Remove agent pages, nav, meta and data so the step can be re-applied cleanly."""
    if not isinstance(defn, dict):
        return defn
    out = dict(defn)
    pages = [p for p in (out.get("pages") or []) if not (isinstance(p, dict) and _is_agent_page_id(p.get("id")))]
    nav = [n for n in (out.get("navigation") or []) if not (isinstance(n, dict) and _is_agent_page_id(n.get("pageId")))]
    out["pages"] = [_without_agent_kpis(p) for p in pages]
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


_DASHBOARD_ASK = re.compile(
    r"dashboard kpis?|\bkpis?\s*:|screens?\s*:.*\bdashboard\b|"
    r"\b(dashboard|analytics|predict|observability)\b.*\b(dashboard|analytics|predict|observability)\b",
    re.I | re.S,
)


def is_ecommerce_storefront_prompt(requirement: str = "", prd: str = "") -> bool:
    """Shop apps (cart, login, catalog) stay on the legacy ecommerce track — no KPI agents.

    An explicit dashboard request (Screens / Dashboard KPIs) still gets agents.
    """
    if _DASHBOARD_ASK.search(requirement or ""):
        return False
    try:
        from app_builder.services.fullstack_ecommerce_generator import is_ecommerce_domain

        return bool(is_ecommerce_domain(requirement or "", "", ""))
    except Exception:
        return bool(re.search(r"\b(ecommerce|e-commerce|shopping cart|online store)\b", requirement or "", re.I))


def agents_applicable(defn: Dict[str, Any]) -> bool:
    meta = defn.get("meta") if isinstance(defn.get("meta"), dict) else {}
    caps = meta.get("capabilities") or []
    if str(meta.get("domain") or "").lower() in {"others", "other", "general"}:
        return False
    if str(meta.get("domain") or "").lower() == "sap" or "sap_similar_tickets" in caps:
        return False
    if str(meta.get("domain") or "").lower() in ("ecommerce", "retail") and is_ecommerce_storefront_prompt(
        str(meta.get("requirement") or ""), ""
    ):
        return False
    if is_ecommerce_storefront_prompt(str(meta.get("requirement") or ""), ""):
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

    pages = pages + new_pages
    nav = nav + new_nav
    pages, nav = _canonical_shell_order(pages, nav)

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


def _shell_band(page_id: str, label: str = "") -> int:
    """0 Dashboard, 1 AI Agents, 2 Analytics, 3 Predict, 4 Observability, 5 other."""
    pid = str(page_id or "").lower()
    blob = f"{pid} {label}".lower()
    if pid == "dashboard" or blob.strip() == "dashboard":
        return 0
    if pid.startswith("agent_") or (re.search(r"\bagent\b", blob) and "observability" not in blob):
        return 1
    if pid == "analytics" or "analytics" in blob:
        return 2
    if pid == "predict" or re.search(r"\bpredict\b", blob):
        return 3
    if pid == "observability" or "observability" in blob:
        return 4
    return 5


def _canonical_shell_order(
    pages: List[Dict[str, Any]], nav: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Force Predict above Observability and keep AI Agents between them."""
    agent_order: Dict[str, int] = {}
    for n in nav:
        if not isinstance(n, dict):
            continue
        pid = str(n.get("pageId") or "")
        if not pid.startswith("agent_"):
            continue
        badge = str(n.get("badge") or "")
        label = str(n.get("label") or "")
        m = re.search(r"(\d+)", badge) or re.match(r"(\d+)[\.\)]", label)
        agent_order[pid] = int(m.group(1)) if m else 50 + len(agent_order)

    def nav_key(n: Dict[str, Any]) -> Tuple[int, int, str]:
        pid = str(n.get("pageId") or "")
        band = _shell_band(pid, str(n.get("label") or ""))
        sub = agent_order.get(pid, 0) if band == 1 else 0
        return (band, sub, pid)

    def page_key(p: Dict[str, Any]) -> Tuple[int, int, str]:
        pid = str(p.get("id") or "")
        band = _shell_band(pid, str(p.get("title") or ""))
        sub = agent_order.get(pid, 0) if band == 1 else 0
        return (band, sub, pid)

    nav_sorted = sorted([n for n in nav if isinstance(n, dict)], key=nav_key)
    pages_sorted = sorted([p for p in pages if isinstance(p, dict)], key=page_key)
    return pages_sorted, nav_sorted


def apply_kpi_agents(defn: Dict[str, Any], *, requirement: str = "", prd: str = "") -> Dict[str, Any]:
    """Sync, idempotent: add one screen per named agent, or per Dashboard KPI. Never raises."""
    try:
        if not isinstance(defn, dict) or not agents_applicable(defn):
            return defn
        base = strip_kpi_agents(defn)
        meta = base.get("meta") if isinstance(base.get("meta"), dict) else {}
        req = requirement or str(meta.get("requirement") or "")
        if is_ecommerce_storefront_prompt(req, prd):
            return base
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
            start_msg = (
                f"{spec['name']}: building the screen from «{spec['objective']}»"
                if spec.get("named")
                else f"{spec['name']}: deriving spec from KPI «{spec['kpi']['label']}»"
            )
            await emit(event_payload(spec, "agent_start", start_msg, stage="spec", pct=STAGE_PCT["spec"]))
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
