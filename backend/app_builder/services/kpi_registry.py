"""Single place to align dashboard KPI labels (PRD/prompt) with stable valueKeys."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from app_builder.services.prd_structure_parser import page_prompt_context

_COLORS = ("primary", "success", "warning", "error", "info", "default")

# Stable keys used by ticket_analytics.apply_support_derived_data
SUPPORT_CANONICAL_KEYS = frozenset(
    {
        "total_tickets",
        "tickets_open",
        "tickets_closed",
        "critical_open_tickets",
        "resolution_rate_pct",
    }
)

_TICKET_LABEL_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("total_tickets", re.compile(r"total\s+tickets?|number of tickets?|all tickets?|ticket count", re.I)),
    ("tickets_open", re.compile(r"\bopen\b.*\bticket|\bticket.*\bopen|in[- ]progress|pending tickets?", re.I)),
    ("tickets_closed", re.compile(r"\bclosed\b.*\bticket|\bresolved\b.*\bticket|completed tickets?", re.I)),
    ("critical_open_tickets", re.compile(r"critical\s+(open\s+)?tickets?|\burgent\b.*\bticket|\bp1\b", re.I)),
    ("resolution_rate_pct", re.compile(r"resolution rate|resolved rate|closure rate", re.I)),
)


_INVISIBLE_CHARS = re.compile("[\u00ad\u200b-\u200f\u2028\u2029\u202a-\u202e\u2060-\u2064\ufeff]")
_ODD_SPACES = re.compile("[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000\t]")


def normalize_prompt_text(text: str) -> str:
    """Prompts pasted from chat apps carry word joiners / NBSPs (e.g. '1.\u2060 \u2060Inventory Agent')."""
    out = _INVISIBLE_CHARS.sub("", str(text or ""))
    out = _ODD_SPACES.sub(" ", out)
    out = out.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"[ ]{2,}", " ", out)


def _slug_value_key(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (label or "").lower()).strip("_")[:40]


def extract_formal_kpi_labels(
    *,
    prd: str = "",
    requirement: str = "",
    page_title: str = "Dashboard",
    page_id: str = "dashboard",
) -> List[str]:
    """KPI names from **KPIs:** subsection and explicit 'Dashboard KPIs:' in requirement."""
    from app_builder.services.page_layout_intent import _subsection_text, _bullets

    requirement = normalize_prompt_text(requirement)
    # Do not append the full requirement into the KPI subsection — prose lines look like KPIs.
    section = page_prompt_context(
        prd,
        requirement,
        page_title,
        page_id,
        include_requirement_tail=False,
    )
    labels: List[str] = []
    seen: set[str] = set()

    def add(raw: str) -> None:
        label = re.sub(r"^\*+|\*+$", "", (raw or "").strip())
        label = re.sub(r"^[-*•\s]+", "", label)
        if ":" in label and not label.lower().startswith("http"):
            label = label.split(":")[-1].strip()
        # Reject prompt sentences accidentally pulled into the KPI list.
        if re.match(r"^(line|bar|donut|pie)\s+chart\b", label, re.I) or re.search(r"\btrend\b", label, re.I):
            return
        if len(label.split()) > 8 or re.search(r"\b(with|including|screens?|application|agent)\b", label, re.I):
            return
        key = label.lower()
        if 2 < len(label) < 80 and key not in seen:
            seen.add(key)
            labels.append(label)

    kpi_block = _subsection_text(section, "kpis") or _subsection_text(section, "kpi")
    for line in _bullets(kpi_block):
        # Charts under a mis-parsed block are not KPIs.
        if re.match(r"^(line|bar|donut|pie)\s+chart\b", line, re.I):
            continue
        if re.search(r"\btrend\b", line, re.I) and "kpi" not in line.lower():
            continue
        add(line)

    req = requirement or ""
    m = re.search(
        r"(?is)(?:dashboard\s+)?kpis?\s*:?\s*\n((?:[ \t]*[-*•][^\n]+\n?)+)",
        req,
    )
    if m:
        for line in _bullets(m.group(1)):
            add(line)

    # "Dashboard — only these 3 KPIs …\n1. Average OTD …\n2. …"
    # Stop before Analytics/Predict so chart "Trend by …" lines are not KPIs.
    m2 = re.search(
        r"(?is)dashboard[^\n]{0,120}?(?:only\s+these\s+\d+\s+)?kpis?\b[^\n]*\n"
        r"((?:\s*\d+[\.\)]\s*.+\n?)+?)"
        r"(?=\n\s*(?:analytics|predict|observability|also include)\b|\Z)",
        req,
    )
    if m2:
        for line in re.findall(r"(?m)^\s*\d+[\.\)]\s*(.+)$", m2.group(1)):
            # Keep the human label before an em-dash / "— avg of …" hint.
            clean = re.split(r"\s+[—\-–]\s+", line.strip(), maxsplit=1)[0].strip()
            if re.search(r"\btrend\b", clean, re.I):
                continue
            add(clean)

    # Same line: "Dashboard KPIs: Total Inventory Value, Low Stock Items, High Risk Materials"
    inline = re.search(r"(?im)^(?:.*\b)?(?:dashboard\s+)?kpis?\s*:\s*(\S[^\n]*)$", req)
    if inline:
        chunk = inline.group(1).strip()
        if chunk and not chunk.startswith(("-", "*", "•")):
            for part in re.split(r"\s*,\s*|\s*;\s*", chunk):
                clean = re.split(r"\s+[—\-–]\s+", part.strip(), maxsplit=1)[0].strip()
                clean = re.sub(r"^\d+[\.\)]\s*", "", clean).strip()
                if clean:
                    add(clean)

    return labels[:8]


def _canonical_kpi_value_key(label: str) -> str:
    """Map prompt KPI labels onto stable compute keys (not raw column slugs)."""
    lab = (label or "").lower()
    if re.search(r"on[- ]?time|otd|delivery", lab):
        return "avg_on_time_delivery_pct"
    if re.search(r"defect", lab):
        return "avg_defect_rate_pct"
    if re.search(r"spend|procurement", lab) and re.search(r"total|sum|annual", lab):
        return "total_primary_spend"
    if re.search(r"high.?risk", lab):
        return "high_risk_count"
    if re.search(r"\brating\b", lab):
        return "avg_vendor_rating"
    if re.search(r"\brecords?\b|\bvendors?\b|\bcount\b", lab) and (
        re.search(r"total|count|number", lab) or lab.strip() in ("records", "vendors", "count")
    ):
        return "total_records"
    return _slug_value_key(label)


_FORMULA_KPI_LABEL = re.compile(
    r"^(average|avg|sum|total|count|min|max)\s+of\s+[a-z0-9_]+$",
    re.I,
)


def is_formula_kpi_label(label: str) -> bool:
    """True for LLM junk like 'Average of on_time_delivery_pct'."""
    return bool(_FORMULA_KPI_LABEL.match((label or "").strip()))


def prompt_kpi_cap(requirement: str = "", prd: str = "") -> Optional[int]:
    """Parse 'only these N KPIs' from the user prompt, or count of declared Dashboard KPIs."""
    blob = f"{requirement or ''}\n{prd or ''}"
    m = re.search(r"(?is)only\s+these\s+(\d+)\s+kpis?\b", blob)
    if m:
        return max(1, min(8, int(m.group(1))))
    # When the Dashboard **KPIs:** list is explicit, cap to that count (no extras).
    declared = extract_formal_kpi_labels(
        prd=prd,
        requirement=requirement,
        page_title="Dashboard",
        page_id="dashboard",
    )
    if 1 <= len(declared) <= 8:
        return len(declared)
    return None


def dedupe_kpi_items_by_value_key(
    items: List[Dict[str, Any]],
    *,
    cap: Optional[int] = None,
) -> List[Dict[str, str]]:
    """One card per valueKey — prefer human labels over 'Average of column' junk."""
    best: Dict[str, Dict[str, str]] = {}
    order: List[str] = []
    for i, raw in enumerate(items or []):
        if not isinstance(raw, dict):
            continue
        label = str(raw.get("label") or "").strip()
        if not label:
            continue
        vk = (
            _canonical_kpi_value_key(label)
            or str(raw.get("valueKey") or "").strip()
            or _slug_value_key(label)
            or f"metric_{i}"
        )
        color = str(raw.get("color") or _COLORS[len(order) % len(_COLORS)])
        candidate = {"label": label, "valueKey": vk, "color": color if color in _COLORS else _COLORS[len(order) % len(_COLORS)]}
        prev = best.get(vk)
        if prev is None:
            best[vk] = candidate
            order.append(vk)
            continue
        # Prefer non-formula / richer prompt labels when keys collide.
        prev_formula = is_formula_kpi_label(str(prev.get("label") or ""))
        cur_formula = is_formula_kpi_label(label)
        if prev_formula and not cur_formula:
            best[vk] = candidate
        elif prev_formula == cur_formula and len(label) > len(str(prev.get("label") or "")):
            best[vk] = candidate
    out = [best[k] for k in order]
    if cap is not None:
        out = out[:cap]
    return out


def kpi_items_from_formal_labels(labels: List[str]) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    for i, label in enumerate(labels):
        vk = _canonical_kpi_value_key(label) or _slug_value_key(label) or f"metric_{i}"
        items.append(
            {"label": label, "valueKey": vk, "color": _COLORS[i % len(_COLORS)]},
        )
    return dedupe_kpi_items_by_value_key(items)


def dashboard_kpi_items_from_prompt(
    *,
    prd: str = "",
    requirement: str = "",
    page_title: str = "Dashboard",
    page_id: str = "dashboard",
) -> List[Dict[str, str]]:
    """PRD/prompt KPI row items (labels + slug valueKeys), or empty if none declared."""
    labels = extract_formal_kpi_labels(
        prd=prd,
        requirement=requirement,
        page_title=page_title,
        page_id=page_id,
    )
    if len(labels) < 1:
        return []
    items = kpi_items_from_formal_labels(labels)
    cap = prompt_kpi_cap(requirement, prd)
    if cap is not None:
        items = items[:cap]
    return items


def is_canonical_support_kpi_row(items: List[Dict[str, Any]]) -> bool:
    if not items:
        return False
    keys = {str(i.get("valueKey") or "") for i in items if isinstance(i, dict)}
    return len(keys & SUPPORT_CANONICAL_KEYS) >= 3


def merge_prompt_labels_onto_canonical(
    canonical_items: List[Dict[str, Any]],
    prompt_items: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Keep stable valueKeys; prefer PRD/prompt label text when it matches semantically."""
    prompt_labels = [
        str(p.get("label") or "").strip()
        for p in prompt_items
        if isinstance(p, dict) and str(p.get("label") or "").strip()
    ]
    used: set[int] = set()
    out: List[Dict[str, str]] = []

    for item in canonical_items:
        if not isinstance(item, dict):
            continue
        vk = str(item.get("valueKey") or "")
        default_label = str(item.get("label") or vk)
        color = str(item.get("color") or "primary")
        chosen = default_label

        pattern = next((pat for key, pat in _TICKET_LABEL_PATTERNS if key == vk), None)
        if pattern and prompt_labels:
            for idx, pl in enumerate(prompt_labels):
                if idx in used:
                    continue
                if pattern.search(pl):
                    chosen = pl
                    used.add(idx)
                    break

        if chosen == default_label and prompt_labels and not pattern:
            best_idx = -1
            best_score = 0
            norm_def = re.sub(r"[^a-z0-9]+", " ", default_label.lower()).split()
            for idx, pl in enumerate(prompt_labels):
                if idx in used:
                    continue
                tokens = re.sub(r"[^a-z0-9]+", " ", pl.lower()).split()
                inter = len(set(norm_def) & set(tokens))
                if inter > best_score:
                    best_score = inter
                    best_idx = idx
            if best_idx >= 0 and best_score >= 1:
                chosen = prompt_labels[best_idx]
                used.add(best_idx)

        out.append({"label": chosen, "valueKey": vk, "color": color})

    for idx, pl in enumerate(prompt_labels):
        if idx in used:
            continue
        vk = _slug_value_key(pl)
        if vk in SUPPORT_CANONICAL_KEYS or any(i["valueKey"] == vk for i in out):
            continue
        if len(out) >= 8:
            break
        out.append({"label": pl, "valueKey": vk, "color": _COLORS[len(out) % len(_COLORS)]})

    if prompt_labels:
        wanted = [prompt_labels[i] for i in range(len(prompt_labels)) if i in used]
        if len(wanted) >= 2:
            by_label = {str(item.get("label") or ""): item for item in out}
            ordered = [by_label[label] for label in wanted if label in by_label]
            extras = [
                item
                for item in out
                if str(item.get("label") or "") not in set(wanted)
                and str(item.get("label") or "") in prompt_labels
            ]
            if ordered:
                return ordered + extras
    return out


def resolve_dashboard_kpi_data_key(defn: Dict[str, Any]) -> str:
    from app_builder.services.page_layout_intent import resolve_dashboard_page_id

    pages = defn.get("pages") or []
    nav = defn.get("navigation") or []
    page_pairs = [
        (str(p.get("id") or ""), str(p.get("title") or ""))
        for p in pages
        if isinstance(p, dict)
    ]
    nav_ids = [
        str(n.get("pageId") or n.get("page_id") or "")
        for n in nav
        if isinstance(n, dict)
    ]
    dash_id = resolve_dashboard_page_id(page_pairs, nav_ids) or "dashboard"
    return f"kpis_{dash_id}"


def sync_kpi_bundle_alias(bag: Dict[str, Any], bundle_key: str) -> None:
    """Keep kpis_dashboard in sync when dashboard page id is not literally 'dashboard'."""
    if not bundle_key or bundle_key == "kpis_dashboard":
        return
    primary = bag.get(bundle_key)
    if isinstance(primary, dict):
        bag["kpis_dashboard"] = dict(primary)