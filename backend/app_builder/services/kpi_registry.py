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
    ("total_tickets", re.compile(r"\btotal\b|number of|count of|all ticket", re.I)),
    ("tickets_open", re.compile(r"\bopen\b|in[- ]progress|pending|active ticket", re.I)),
    ("tickets_closed", re.compile(r"\bclosed\b|\bresolved\b|completed ticket", re.I)),
    ("critical_open_tickets", re.compile(r"\bcritical\b|\burgent\b|\bp1\b", re.I)),
    ("resolution_rate_pct", re.compile(r"resolution rate|resolved rate|closure rate", re.I)),
)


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

    section = page_prompt_context(
        prd,
        requirement,
        page_title,
        page_id,
        include_requirement_tail=True,
    )
    labels: List[str] = []
    seen: set[str] = set()

    def add(raw: str) -> None:
        label = re.sub(r"^\*+|\*+$", "", (raw or "").strip())
        label = re.sub(r"^[-*•\s]+", "", label)
        if ":" in label and not label.lower().startswith("http"):
            label = label.split(":")[-1].strip()
        key = label.lower()
        if 2 < len(label) < 80 and key not in seen:
            seen.add(key)
            labels.append(label)

    kpi_block = _subsection_text(section, "kpis") or _subsection_text(section, "kpi")
    for line in _bullets(kpi_block):
        add(line)

    req = requirement or ""
    m = re.search(
        r"(?is)(?:dashboard\s+)?kpis?\s*:?\s*\n((?:\s*[-*•].+\n?)+)",
        req,
    )
    if m:
        for line in _bullets(m.group(1)):
            add(line)

    return labels[:8]


def kpi_items_from_formal_labels(labels: List[str]) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    for i, label in enumerate(labels):
        vk = _slug_value_key(label) or f"metric_{i}"
        items.append(
            {"label": label, "valueKey": vk, "color": _COLORS[i % len(_COLORS)]},
        )
    return items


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
    return kpi_items_from_formal_labels(labels)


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