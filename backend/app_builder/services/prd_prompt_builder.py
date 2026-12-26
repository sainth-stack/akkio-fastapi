"""Build PRD system/user prompts from the user requirement (prompt-faithful, page-aware)."""
from __future__ import annotations

import re
from typing import List, Tuple

from app_builder.services.app_definition_generator import (
    _normalize_prompt_text,
    _screens_from_numbered_prompt_list,
    _screens_from_requirement_phrase,
    resolve_app_display_name,
)

from app_builder.services.kpi_agents import AGENTS_PRD_RULES, parse_named_agents
from app_builder.services.kpi_registry import extract_formal_kpi_labels

_GENERIC_PRD_SYSTEM = """You are a Product Requirements Document (PRD) specialist.
Write a CLEAR, prompt-faithful PRD in Markdown. The user's prompt is the single source of truth.

Rules:
- Do not add login/authentication unless the user asked for it.
- Do not switch domains (e.g. do not write "anomaly detection" if the user asked for manufacturing quality).
- Use short sentences and bullet lists; avoid long paragraphs.
- Feature names, page names, and metrics must come from the user prompt.

Structure (use these headings exactly):

# [Product Name]

## Product Overview
[2–4 sentences describing what the product is and who uses it — from the prompt only]

## Goals
- [3–5 measurable goals tied to the prompt]

## Application Pages
[One subsection per page the user requested — see page list in the user message]

## Functional Requirements
- [Actionable FR bullets; each should map to a page or cross-cutting behavior from the prompt]

## Non-Functional Requirements
- [Brief NFR: performance, usability, export/print if mentioned]

Formatting:
- Under **Application Pages**, use `### PageName` for each screen (exact names from the user).
- For each page include only the subsections that apply, using these labels:
  **Purpose:**, **KPIs:**, **Charts:**, **Filters:**, **Actions:**, **Table columns:**
- Charts: prefix with type — `Line chart:`, `Bar chart:`, `Donut chart:` (one idea per bullet).
- On **Analytics** pages: exactly **3 Line chart** bullets for trend analysis. Every chart title MUST include the word **Trend** (e.g. `Line chart: Stock Quantity vs Reorder Level Trend by Material`). If the user omitted "Trend", rewrite the title to include it — keep the same metrics/dimensions. Do not use Bar/Donut charts on Analytics.
- KPIs: one metric per bullet, using names from the user prompt.
- Do not duplicate the same widget on every page unless the prompt says so.
- **KPIs:** subsection ONLY on the Dashboard (or Home/Overview) page — never on other pages. Other pages use Charts, Table columns, Filters, Actions as needed.
- Do not add a Tech Stack section unless building a fullstack enterprise app.
- After **Application Pages**, add the `## AI Agents` section described below.
- The generated app includes an in-app **Data assistant** chat (floating button) that answers from KPI/chart/table data — keep metrics in data.json consistent with PRD labels.
""" + AGENTS_PRD_RULES


def _asks_maintenance(requirement: str) -> bool:
    return bool(re.search(r"maintenance|\bmtbf\b|\bmttr\b|work order|downtime|\boee\b", requirement or "", re.I))


def _asks_material_inventory(requirement: str) -> bool:
    return bool(
        re.search(
            r"\bmaterials?\b|material management|inventory management|inventory\b|"
            r"warehouse|\bsku\b|reorder|safety stock|stock-?out",
            requirement or "",
            re.I,
        )
    )


def _asks_observability(requirement: str) -> bool:
    return bool(re.search(
        r"observability|token|model cost|\bllm\b|track prompt|track output|usage monitor",
        requirement or "",
        re.I,
    ))


def _page_layout_hint(page: str, requirement: str = "") -> str:
    low = (page or "").lower()
    if re.search(r"\b(dashboard|home|overview)\b", low):
        if _asks_maintenance(requirement):
            return (
                "Layout: **KPIs** + **Charts** for the maintenance metrics named in the prompt. "
                "Table columns describe those maintenance records."
            )
        return (
            "Layout: **KPIs** + **Charts** using only metrics named in the user prompt. "
            "Do not import a maintenance, quality, or plant template. "
            "Table columns must name the entities in the prompt."
        )
    if re.search(r"\breports?\b", low):
        return "Layout: **Charts only**. No **Table columns**, no **Actions** (no export/download buttons in the UI). Omit **Filters** unless the user requested filters."
    if re.search(r"\banalytics?\b", low):
        return (
            "Layout: **Charts only** — exactly **3 Line chart** bullets for trend analysis. "
            "Every Analytics chart title MUST include the word **Trend** "
            "(rewrite user chart names to add Trend if missing; keep the same metrics/axes). "
            "Use `Line chart:` prefix only (no bar/donut on Analytics). "
            "Do not import a maintenance or plant template. "
            "No **Table columns** (tables belong on Dashboard). Omit **Filters** unless the user requested filters."
        )
    return ""


def infer_pages_from_requirement(requirement: str) -> List[str]:
    combined = _normalize_prompt_text(requirement or "")
    screens = _screens_from_numbered_prompt_list(combined)
    if len(screens) < 2:
        screens = _screens_from_requirement_phrase(combined)
    titles = [str(s.get("title") or "").strip() for s in screens if s.get("title")]
    return titles


def is_multi_page_dashboard_prompt(requirement: str) -> bool:
    req = requirement or ""
    try:
        from app_builder.services.kpi_agents import is_ecommerce_storefront_prompt

        if is_ecommerce_storefront_prompt(req, ""):
            return False
    except Exception:
        pass
    pages = infer_pages_from_requirement(req)
    if len(pages) >= 2:
        return True
    return bool(
        re.search(
            r"\b(dashboard|sessions?|reports?|analytics)\b.*\b(dashboard|sessions?|reports?|analytics)\b",
            req,
            re.I,
        )
        or re.search(r"with\s+\d+\s+pages?", req, re.I)
    )


def _page_spec_template(page: str, requirement: str = "") -> str:
    hint = _page_layout_hint(page, requirement)
    hint_line = f"\n[{hint}]\n" if hint else "\n"
    return f"""### {page}
**Purpose:** [One sentence — what the user does on {page}; infer from the prompt, any domain]
{hint_line}
**KPIs:**
- [Metric bullets ONLY if this page shows summary numbers from the user prompt; otherwise omit this whole subsection]

**Charts:**
- [Line/Bar/Donut chart bullets with the prompt's own metrics — e.g. "Line chart: the prompt's primary metric over time"]

**Filters:**
- [Search/date/select filters needed on this page only]

**Actions:**
- [Buttons such as Export PDF, Create record — only if relevant]

**Table columns:**
- [Column bullets for the records named in the prompt; omit this subsection if the page is not a list]
"""


_ECOMMERCE_PRD_SYSTEM = """You are a Product Requirements Document (PRD) specialist for a simple ecommerce shop.
Write a CLEAR, prompt-faithful PRD in Markdown. The user's prompt is the single source of truth.

This is a shopping app, not an analytics dashboard.
- Do NOT add KPI cards, charts, trend lines, analytics pages, or AI agents.
- Do NOT invent metrics the user did not ask for.
- Include login/register and admin only when the user asked for them.
- Product catalog must match the shop type in the prompt (pharmacy, fashion, grocery, food, books, electronics). If the prompt only says shop/store/ecommerce, use a general retail catalog.

Structure (use these headings exactly):

# [Product Name]

## Product Overview
[2–4 sentences: shop, customers, admins if requested]

## Goals
- [3–5 goals about browsing, cart, checkout, and orders]

## Application Pages
### Home
**Purpose:** Storefront landing with featured products and a link to the catalog.
**Actions:** Browse products, Open cart

### Register
**Purpose:** Create a customer account.
**Actions:** Register

### Login
**Purpose:** Sign in.
**Actions:** Login

### Products
**Purpose:** Product listing the user can browse and filter.
**Filters:** Category, search
**Actions:** View details, Add to cart
**Table columns:** Product name, Price, Stock, Category

### Product Detail
**Purpose:** One product: image, price, description, stock.
**Actions:** Add to cart

### Cart
**Purpose:** Review items, change quantity, remove items.
**Actions:** Update quantity, Remove, Proceed to checkout

### Checkout
**Purpose:** Place the order from the cart.
**Actions:** Place order

### Order Confirmation
**Purpose:** Show the placed order.

### Orders
**Purpose:** Customer order history. Admin can view all orders when admin features were requested.
**Actions:** View order

## Functional Requirements
- [Bullets for listing, detail, cart, checkout, login, and admin product/order management if requested]

## Non-Functional Requirements
- [Brief usability and performance notes]

Do not add a Tech Stack section unless the instructions below ask for a fullstack app.
"""


def build_prd_prompts(
    requirement: str,
    *,
    fullstack_addendum: str = "",
    domain: str = "",
    template_brief: str = "",
) -> Tuple[str, str]:
    """Return (system_prompt, user_prompt) for PRD generation."""
    product_name = resolve_app_display_name(requirement=requirement)
    if (domain or "").strip().lower() in {"others", "other", "general"}:
        system_prompt = """You are a Product Requirements Document (PRD) specialist.
Write a CLEAR, prompt-faithful PRD in Markdown. The user's prompt is the single source of truth.

Rules:
- Build the application the user asked for: timesheets, expenses, travel, resume review, or any other app.
- Do not turn the app into manufacturing, inventory, plant maintenance, or a retail store.
- Do not add login unless the user asked for it.
- If the user gave rules, copy those rules into the PRD. Do not weaken them.
- Use short sentences and bullet lists.

Structure (use these headings exactly):

# [Product Name]

## Product Overview

## Goals

## Application Pages
Use ### PageName for each page in the template brief. For each page include Purpose, and KPIs, Charts, or Table columns only when that page needs them.

## Functional Requirements

## Non-Functional Requirements
"""
        if fullstack_addendum:
            system_prompt += "\n" + fullstack_addendum
        user_prompt = f"""Write the PRD for this product.

--- USER PROMPT (source of truth) ---
{requirement.strip()}
--- END PROMPT ---

Product name: {product_name}

{template_brief}
"""
        return system_prompt, user_prompt
    try:
        from app_builder.services.kpi_agents import is_ecommerce_storefront_prompt

        if is_ecommerce_storefront_prompt(requirement, ""):
            system_prompt = _ECOMMERCE_PRD_SYSTEM
            if fullstack_addendum:
                system_prompt += "\n" + fullstack_addendum
                system_prompt += (
                    "\nFor this shop, Application Modules are the shop screens above "
                    "(Home, Login, Register, Products, Product Detail, Cart, Checkout, Orders). "
                    "Do not add KPI dashboards or charts.\n"
                )
            user_prompt = f"""Write the PRD for this ecommerce shop.

--- USER PROMPT (source of truth) ---
{requirement.strip()}
--- END PROMPT ---

Product name: {product_name}
Describe the shop screens only: product listing, product detail, cart, checkout, and login/admin if the prompt asks for them.
Do not add KPIs, charts, or analytics.
"""
            return system_prompt, user_prompt
    except Exception:
        pass
    pages = infer_pages_from_requirement(requirement)

    maintenance = _asks_maintenance(requirement)
    observability = _asks_observability(requirement)
    material = _asks_material_inventory(requirement)
    declared_kpis = extract_formal_kpi_labels(requirement=requirement)
    named_agents = parse_named_agents(requirement)
    kpi_defs = ""
    if material and not maintenance and declared_kpis:
        kpi_lines = "\n".join(f"- {label}" for label in declared_kpis)
        kpi_defs += f"""
## Dashboard KPIs (use only these, in this order)
{kpi_lines}
Do not add other inventory KPIs. Dashboard KPIs are not AI agents.
"""
    elif material and not maintenance and named_agents:
        kpi_defs += """
## Dashboard KPIs
Use only KPI names the user wrote. Do not invent a standard inventory KPI list.
Dashboard KPIs are not AI agents.
"""
    elif material and not maintenance:
        kpi_defs += """
## Material / inventory KPIs (Dashboard only)
Use these KPI names on the Dashboard **KPIs:** subsection — not on Analytics or Reports:
- Total Inventory Value (sum of on-hand qty × unit cost)
- Total Materials (count of active SKUs)
- Stock Availability (available vs required stock)
- Low Stock Items (below reorder point)
- Overstock Value (excess inventory value)
- Inventory Turnover (stock movement efficiency)
- Open Purchase Orders (pending procurement)
- Material Shortages (materials impacting production)

**Table columns** on Dashboard: sku, product_name, warehouse, quantity_on_hand, reorder_point, unit_cost, status.
Do NOT use inspection_id, production_line, units_inspected for material/inventory prompts.
"""
    if named_agents:
        agent_lines = "\n".join(
            f"{i}. {a['name']}" + (f" — {a['purpose']}" if a.get("purpose") else "")
            for i, a in enumerate(named_agents, start=1)
        )
        kpi_defs += f"""
## Named AI Agents (copy exactly)
{agent_lines}
Write one `## AI Agents` entry per agent above. Do not create agents from Dashboard KPIs.
"""
    if observability:
        kpi_defs += """
## Observability scope note
LLM Observability (prompts, tokens, model cost, outputs) is a **dedicated monitoring page** already
provided by the platform. It must NOT appear as dashboard KPIs, chart series, or table columns.
Dashboard KPIs must come from the **operational domain** of the app (e.g. output units, cycle time,
efficiency, throughput) — never from LLM usage counters (total outputs, tokens used, model cost).
The Observability page is listed in the navigation separately and populated at runtime.
"""
    if maintenance:
        kpi_defs = """
## KPI Definitions
- **Total Maintenance Work Orders:** Count of open + closed work orders in the selected period.
- **MTBF (Mean Time Between Failures):** Average operating time between unplanned failures (hours).
- **MTTR (Mean Time to Repair):** Average time from failure detection to restored operation (hours).

## Maintenance status workflow
- **Scheduled** → **In progress** → **Completed** (preventive/corrective)
- **Breakdown reported** → **Triaged** → **Repair in progress** → **Resolved** / **Deferred**
- Use green for operational/resolved, amber for scheduled/warning, red for critical/breakdown.
"""

    if is_multi_page_dashboard_prompt(requirement):
        page_block = "\n".join(_page_spec_template(p, requirement) for p in pages) if pages else _page_spec_template("Dashboard", requirement)
        system_prompt = f"""You are a senior product manager writing a PRD for a multi-page SaaS web application.

Product name (short brand — 1–2 words for the app shell): {product_name}

The user prompt defines pages, KPIs, charts, tables, and workflows. You MUST:
1. Use the exact application page names: {", ".join(pages) if pages else "as stated in the prompt"}.
2. Expand each page with concrete KPIs, charts, filters, and table columns taken only from the user prompt. Do not add metrics the user did not name.
3. NEVER use document section titles (Product Overview, Business Requirements, Functional Requirements) as application page names.
4. NEVER replace the product with a different concept (e.g. generic anomaly platform).

Required Markdown outline:

# {product_name}

## Product Overview

## Goals

## Application Pages
{page_block}
{kpi_defs}
{AGENTS_PRD_RULES}
## Functional Requirements

## Non-Functional Requirements

Keep **Process flows / use cases** to at most 3 short bullets under Goals OR omit them.
Chart bullets must start with Line chart / Bar chart / Donut chart.
On Analytics pages: exactly 3 Line chart bullets; every title MUST include the word Trend (add it if omitted).
"""
        if observability:
            system_prompt += """
IMPORTANT — Observability separation:
LLM Observability (prompts sent, outputs received, tokens, model cost) is a SEPARATE platform page — do NOT list those as dashboard KPIs or chart metrics. Dashboard KPIs must be operational (output units, throughput, efficiency, cycle time, etc.). The Observability nav page is added automatically.
"""
        if fullstack_addendum:
            system_prompt += "\n" + fullstack_addendum
    else:
        system_prompt = _GENERIC_PRD_SYSTEM
        try:
            from app_builder.services.kpi_agents import is_ecommerce_storefront_prompt

            if is_ecommerce_storefront_prompt(requirement, ""):
                system_prompt = system_prompt.replace(AGENTS_PRD_RULES, "").replace(
                    "- After **Application Pages**, add the `## AI Agents` section described below.\n",
                    "",
                )
        except Exception:
            pass
        if fullstack_addendum:
            system_prompt += "\n" + fullstack_addendum

    page_line = ", ".join(pages) if pages else "(derive from prompt)"
    user_prompt = f"""Write the PRD for this product.

--- USER PROMPT (source of truth) ---
{requirement.strip()}
--- END PROMPT ---

Product name: {product_name}
Application pages to document under ## Application Pages: {page_line}

Follow the structure in your instructions. Be specific and implementation-ready for UI generation (KPI cards, charts, tables, filters).
If the user listed AI agents, document exactly those agents. Do not turn Dashboard KPIs into agents."""

    return system_prompt, user_prompt
