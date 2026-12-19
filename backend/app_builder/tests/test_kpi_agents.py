"""Dynamic per-KPI AI agents — derivation, idempotency, data, nav, streaming."""
from __future__ import annotations

import asyncio
import os
import re
import unittest

os.environ.setdefault("KPI_AGENT_STAGE_DELAY", "0")

from app_builder.services.kpi_agents import (
    INTENT_AVERAGE,
    INTENT_COUNT,
    INTENT_MONEY,
    INTENT_RATE,
    _kpi_intent,
    agent_name_for_kpi,
    apply_kpi_agents,
    derive_agent_specs,
    parse_prd_agents,
    run_agent_codegen_events,
    run_kpi_agents_phase,
    strip_kpi_agents,
)
from app_builder.services.operational_metrics_compute import apply_source_data_pipeline
from app_builder.services.prompt_source_upload import apply_uploaded_source

COLUMNS = ["Plant", "Month", "Inventory Value Inr", "Inventory Aging Days", "Stockout Incidents"]
ROWS = [
    {"Plant": "Hyderabad", "Month": "Jan", "Inventory Value Inr": 4500000, "Inventory Aging Days": 25, "Stockout Incidents": 4},
    {"Plant": "Chennai", "Month": "Jan", "Inventory Value Inr": 3800000, "Inventory Aging Days": 35, "Stockout Incidents": 6},
    {"Plant": "Pune", "Month": "Jan", "Inventory Value Inr": 2900000, "Inventory Aging Days": 30, "Stockout Incidents": 2},
    {"Plant": "Hyderabad", "Month": "Feb", "Inventory Value Inr": 4700000, "Inventory Aging Days": 28, "Stockout Incidents": 3},
    {"Plant": "Chennai", "Month": "Feb", "Inventory Value Inr": 3900000, "Inventory Aging Days": 33, "Stockout Incidents": 5},
    {"Plant": "Pune", "Month": "Feb", "Inventory Value Inr": 3100000, "Inventory Aging Days": 29, "Stockout Incidents": 1},
]
PRD = (
    "### Dashboard\n**KPIs:**\n\nTotal Inventory Value\nInventory Aging\nStockout Incidents\n\n"
    "### Analytics\n**Charts:**\n\nLine chart: Total Inventory Value Trend\n"
    "Line chart: Inventory Aging Trend\nLine chart: Stockout Incidents Trend\n"
)
REQ = "Manufacturing Inventory Management. Screens: 1. Dashboard 2. Analytics 3. Predict 4. Observability"


def _workspace_definition():
    defn = {
        "meta": {"appName": "Workspace", "domain": "manufacturing"},
        "navigation": [
            {"label": "Dashboard", "path": "/", "pageId": "dashboard"},
            {"label": "Analytics", "path": "/analytics", "pageId": "analytics"},
        ],
        "pages": [
            {"id": "dashboard", "title": "Dashboard", "blocks": []},
            {"id": "analytics", "title": "Analytics", "blocks": []},
        ],
        "data": {},
    }
    upload = {"filename": "Workspace_data_template.xlsx", "columns": COLUMNS, "rows": ROWS}
    out = apply_uploaded_source(defn, upload, requirement=REQ, prd=PRD)
    return apply_source_data_pipeline(out, requirement=REQ, prd=PRD, seed_if_empty=False, recompute_from_source=True)


class KpiAgentNamingTests(unittest.TestCase):
    def test_names_are_derived_not_hardcoded(self):
        self.assertEqual(agent_name_for_kpi("Total Inventory Value"), "Inventory Value Agent")
        self.assertEqual(agent_name_for_kpi("Inventory Aging"), "Inventory Aging Agent")
        self.assertEqual(agent_name_for_kpi("Stockout Incidents"), "Stockout Risk Agent")
        self.assertEqual(agent_name_for_kpi("Average On-Time Delivery %"), "On-Time Delivery Agent")
        self.assertEqual(agent_name_for_kpi("Number of Open Work Orders"), "Open Work Orders Agent")

    def test_prd_agent_section_parsed(self):
        prd = (
            "## Dashboard\n**KPIs:**\n- A\n- B\n\n## AI Agents\n"
            "### 1. Cash Agent\n- KPI: A\n- Purpose: Watches cash.\n"
            "### 2. Risk Agent\n- KPI: B\n- Purpose: Watches risk.\n\n## Analytics\n"
        )
        agents = parse_prd_agents(prd)
        self.assertEqual([a["name"] for a in agents], ["Cash Agent", "Risk Agent"])
        self.assertEqual(agents[1]["purpose"], "Watches risk.")


class KpiAgentApplyTests(unittest.TestCase):
    def test_one_agent_per_kpi_with_nav_group_and_data(self):
        out = _workspace_definition()
        pages = {p["id"]: p for p in out["pages"]}
        agent_pages = [p for p in out["pages"] if p["id"].startswith("agent_")]
        self.assertEqual(len(agent_pages), 3)
        nav = out["navigation"]
        grouped = [n for n in nav if n.get("group") == "AI Agents"]
        self.assertEqual([n["badge"] for n in grouped], ["Agent 1", "Agent 2", "Agent 3"])
        self.assertFalse(re.match(r"^\d+[\.\)]\s*", grouped[0]["label"] or ""))
        self.assertIn("Inventory Value", grouped[0]["label"])
        ids = [n["pageId"] for n in nav]
        # Dashboard → AI Agents → … → Observability
        self.assertEqual(ids[0], "dashboard")
        self.assertTrue(ids[1].startswith("agent_"))
        if "observability" in ids:
            self.assertLess(ids.index(grouped[-1]["pageId"]), ids.index("observability"))
        bag = out["data"]
        for page in agent_pages:
            types = [b["type"] for b in page["blocks"]]
            self.assertEqual(types[0], "kpiRow")
            self.assertEqual(len(page["blocks"][0]["items"]), 3)
            self.assertIn("barChart", types)
            self.assertIn("pieChart", types)
            self.assertIn("lineChart", types)
            for block in page["blocks"][1:]:
                self.assertTrue(bag.get(block["dataKey"]), block)
            kpis = bag[page["blocks"][0]["dataKey"]]
            for item in page["blocks"][0]["items"]:
                self.assertNotIn(kpis.get(item["valueKey"]), (None, ""))
        # primary card equals the Dashboard value (consistency)
        first = agent_pages[0]["blocks"][0]
        self.assertEqual(
            bag[first["dataKey"]][first["items"][0]["valueKey"]], bag["kpis_dashboard"]["total_inventory_value"]
        )
        self.assertEqual(len(out["meta"]["agents"]), 3)
        self.assertIn("kpi_agents", out["meta"]["capabilities"])
        self.assertIn("dashboard", pages)

    def test_idempotent_and_dynamic_count(self):
        out = _workspace_definition()
        again = apply_kpi_agents(out, requirement=REQ, prd=PRD)
        self.assertEqual(
            [p["id"] for p in out["pages"]],
            [p["id"] for p in again["pages"]],
        )
        # drop a KPI → one fewer agent
        dash = next(p for p in again["pages"] if p["id"] == "dashboard")
        kpi = next(b for b in dash["blocks"] if b["type"] == "kpiRow")
        kpi["items"] = kpi["items"][:2]
        fewer = apply_kpi_agents(again, requirement=REQ, prd=PRD)
        self.assertEqual(len([p for p in fewer["pages"] if p["id"].startswith("agent_")]), 2)
        clean = strip_kpi_agents(fewer)
        self.assertFalse([p for p in clean["pages"] if p["id"].startswith("agent_")])
        self.assertFalse([k for k in clean["data"] if k.startswith("agent_") or k.startswith("kpis_agent_")])

    def test_no_row_data_still_builds_non_empty_agents(self):
        defn = {
            "meta": {"appName": "X", "domain": "generic", "capabilities": []},
            "navigation": [
                {"label": "Dashboard", "path": "/", "pageId": "dashboard"},
                {"label": "Analytics", "path": "/analytics", "pageId": "analytics"},
            ],
            "pages": [
                {"id": "dashboard", "title": "Dashboard", "blocks": [
                    {"type": "kpiRow", "dataKey": "kpis_dashboard", "items": [
                        {"label": "Open Cases", "valueKey": "open_cases"},
                        {"label": "SLA Breaches", "valueKey": "sla_breaches"},
                    ]}]},
                {"id": "analytics", "title": "Analytics", "blocks": [
                    {"type": "barChart", "title": "Cases by Team", "dataKey": "cases_team",
                     "xAxisKey": "name", "series": [{"dataKey": "value"}]}]},
            ],
            "data": {
                "kpis_dashboard": {"open_cases": "42", "sla_breaches": "3"},
                "cases_team": [{"name": "A", "value": 5}, {"name": "B", "value": 9}],
            },
        }
        out = apply_kpi_agents(defn)
        agent_pages = [p for p in out["pages"] if p["id"].startswith("agent_")]
        self.assertEqual(len(agent_pages), 2)
        for page in agent_pages:
            self.assertGreaterEqual(len(page["blocks"]), 2)
            for b in page["blocks"][1:]:
                self.assertTrue(out["data"].get(b["dataKey"]))
        primary = out["data"][agent_pages[0]["blocks"][0]["dataKey"]]
        self.assertEqual(list(primary.values())[0], "42")

    def test_sap_apps_skip_agents(self):
        defn = {"meta": {"appName": "S", "domain": "sap"}, "navigation": [], "pages": [], "data": {}}
        self.assertEqual(apply_kpi_agents(defn), defn)

    def test_cap_and_unique_names(self):
        labels = [f"Metric {c}" for c in "ABCDEFGHI"] + ["Metric A"]
        specs = derive_agent_specs(None, labels=labels)
        self.assertEqual(len(specs), 6)
        self.assertEqual(len({s["id"] for s in specs}), 6)


class KpiAgentIntentTests(unittest.TestCase):
    def test_intent_classification(self):
        self.assertEqual(_kpi_intent("Total Vendor Spend", "total_spend", "spend_inr"), INTENT_MONEY)
        self.assertEqual(_kpi_intent("On-Time Delivery Rate", "otd", "on_time_delivery_pct"), INTENT_RATE)
        self.assertEqual(_kpi_intent("Items Below Reorder Point", "below", "reorder_point"), INTENT_COUNT)
        self.assertEqual(_kpi_intent("Average Days of Cover", "cover", "days_of_cover"), INTENT_AVERAGE)
        self.assertEqual(_kpi_intent("Stockout Incidents", "stockouts", "stockout_incidents"), INTENT_MONEY)

    def test_useful_cards_and_canonical_nav(self):
        """Money/rate/count agents get complementary cards; Predict stays above Observability."""
        defn = {
            "meta": {"appName": "Vendors", "domain": "manufacturing", "capabilities": []},
            "navigation": [
                {"label": "Dashboard", "path": "/", "pageId": "dashboard"},
                {"label": "Observability", "path": "/observability", "pageId": "observability"},
                {"label": "Analytics", "path": "/analytics", "pageId": "analytics"},
                {"label": "Predict", "path": "/predict", "pageId": "predict"},
            ],
            "pages": [
                {
                    "id": "dashboard",
                    "title": "Dashboard",
                    "blocks": [
                        {
                            "type": "kpiRow",
                            "dataKey": "kpis_dashboard",
                            "items": [
                                {"label": "Total Vendor Spend", "valueKey": "total_spend"},
                                {"label": "On-Time Delivery Rate", "valueKey": "otd"},
                                {"label": "Items Below Reorder Point", "valueKey": "below"},
                            ],
                        }
                    ],
                },
                {"id": "analytics", "title": "Analytics", "blocks": []},
                {"id": "predict", "title": "Predict", "blocks": []},
                {"id": "observability", "title": "Observability", "blocks": []},
            ],
            "data": {
                "kpis_dashboard": {"total_spend": "₹10L", "otd": "92%", "below": "3"},
                "source_operational_events": [
                    {
                        "vendor_name": "Apex",
                        "plant": "Pune",
                        "category": "Raw",
                        "month": "2025-01",
                        "spend_inr": 500000,
                        "on_time_delivery_pct": 96,
                        "quantity_on_hand": 10,
                        "reorder_point": 50,
                        "risk_level": "Low",
                    },
                    {
                        "vendor_name": "Prime",
                        "plant": "Chennai",
                        "category": "Mech",
                        "month": "2025-01",
                        "spend_inr": 300000,
                        "on_time_delivery_pct": 88,
                        "quantity_on_hand": 20,
                        "reorder_point": 40,
                        "risk_level": "High",
                    },
                    {
                        "vendor_name": "Metro",
                        "plant": "Pune",
                        "category": "Raw",
                        "month": "2025-02",
                        "spend_inr": 200000,
                        "on_time_delivery_pct": 94,
                        "quantity_on_hand": 80,
                        "reorder_point": 30,
                        "risk_level": "Low",
                    },
                    {
                        "vendor_name": "Apex",
                        "plant": "Chennai",
                        "category": "Mech",
                        "month": "2025-02",
                        "spend_inr": 400000,
                        "on_time_delivery_pct": 90,
                        "quantity_on_hand": 5,
                        "reorder_point": 60,
                        "risk_level": "High",
                    },
                ],
            },
        }
        out = apply_kpi_agents(defn)
        ids = [n["pageId"] for n in out["navigation"]]
        self.assertEqual(ids[0], "dashboard")
        self.assertTrue(ids[1].startswith("agent_"))
        self.assertLess(ids.index(ids[1]), ids.index("analytics"))
        self.assertLess(ids.index("analytics"), ids.index("predict"))
        self.assertEqual(ids[-1], "observability")
        self.assertFalse(any(re.match(r"^\d+[\.\)]\s*", n["label"] or "") for n in out["navigation"] if n.get("group") == "AI Agents"))

        agents = {a["name"]: a for a in out["meta"]["agents"]}
        spend = next(a for a in out["meta"]["agents"] if "Spend" in a["name"])
        self.assertEqual(spend["intent"], INTENT_MONEY)
        self.assertTrue(any("Top" in c for c in spend["cards"]))
        self.assertFalse(any(c.startswith("Avg ") for c in spend["cards"]))

        otd = next(a for a in out["meta"]["agents"] if "On-Time" in a["name"] or "Delivery" in a["name"])
        self.assertEqual(otd["intent"], INTENT_RATE)
        self.assertTrue(any("Best" in c or "Worst" in c for c in otd["cards"]))

        below = next(a for a in out["meta"]["agents"] if "Reorder" in a["name"] or "Below" in a["name"])
        self.assertEqual(below["intent"], INTENT_COUNT)
        self.assertIn("% of Records", below["cards"])
        # charts count matching rows, not sum of reorder_point
        page = next(p for p in out["pages"] if p["id"] == below["pageId"])
        bar = next(b for b in page["blocks"] if b["type"] == "barChart")
        series = out["data"][bar["dataKey"]]
        self.assertEqual(sum(r["value"] for r in series), 3.0)


class KpiAgentStreamingTests(unittest.TestCase):
    def test_parallel_phase_streams_per_agent_percent(self):
        base = _workspace_definition()
        base = strip_kpi_agents(base)
        events = []

        async def emit(e):
            events.append(e)

        async def run():
            out = await run_kpi_agents_phase(base, emit, requirement=REQ, prd=PRD)
            await run_agent_codegen_events(out, emit, stage="code", verb="")
            await run_agent_codegen_events(out, emit, stage="route", verb="")
            await run_agent_codegen_events(out, emit, stage="verify", verb="verified")
            return out

        out = asyncio.run(run())
        self.assertEqual(events[0]["event"], "agents_planned")
        self.assertEqual(len(events[0]["agents"]), 3)
        by_agent: dict = {}
        for e in events[1:]:
            by_agent.setdefault(e["agent"], []).append(e["progress_pct"])
        self.assertEqual(len(by_agent), 3)
        for pcts in by_agent.values():
            self.assertEqual(pcts, sorted(pcts))
            self.assertEqual(pcts[-1], 100)
            self.assertEqual(pcts[0], 10)
        completes = [e for e in events if e["event"] == "agent_complete"]
        self.assertEqual(len(completes), 3)
        self.assertEqual(len([p for p in out["pages"] if p["id"].startswith("agent_")]), 3)


class ParallelPageBuildTests(unittest.IsolatedAsyncioTestCase):
    async def test_pages_built_concurrently_and_in_order(self):
        import sys
        import time
        import types
        from unittest.mock import AsyncMock, patch

        from app_builder.schemas.app_definition_llm import AppShellPlan, PageBlocksPlan, PageDataPlan

        shell = AppShellPlan(
            appName="Stock Pulse",
            domain="inventory",
            navigation=[
                {"label": "Dashboard", "path": "/", "pageId": "dashboard"},
                {"label": "Analytics", "path": "/analytics", "pageId": "analytics"},
                {"label": "Reports", "path": "/reports", "pageId": "reports"},
            ],
            pages=[
                {"id": "dashboard", "title": "Dashboard"},
                {"id": "analytics", "title": "Analytics"},
                {"id": "reports", "title": "Reports"},
            ],
        )
        active = {"now": 0, "peak": 0}

        async def response(llm, system, user, schema, label):
            if schema is AppShellPlan:
                return shell
            active["now"] += 1
            active["peak"] = max(active["peak"], active["now"])
            await asyncio.sleep(0.05)
            active["now"] -= 1
            pid = "dashboard" if "dashboard" in label else "analytics" if "analytics" in label else "reports"
            if schema is PageBlocksPlan:
                return PageBlocksPlan(blocks=[
                    {"type": "kpiRow", "dataKey": "shared_kpis", "items": [{"label": "Open", "valueKey": "open"}]},
                    {"type": "lineChart", "title": f"{pid} Trend", "dataKey": "shared_series", "xAxisKey": "name",
                     "series": [{"dataKey": "v"}]},
                ])
            return PageDataPlan(data={"shared_kpis": {"open": pid}, "shared_series": [{"name": "a", "v": 1}, {"name": "b", "v": 2}]})

        from app_builder.services.app_definition_llm_pipeline import generate_app_definition_llm

        sys.modules["llm_helper"] = types.SimpleNamespace(get_llm_for_user=lambda *a, **k: object())
        started = time.time()
        with patch("app_builder.services.app_definition_llm_pipeline._llm_validated", AsyncMock(side_effect=response)), \
                patch("app_builder.services.app_definition_llm_pipeline.validate_page_data", create=True), \
                patch("app_builder.services.generated_data_validation.validate_page_data", lambda *a, **k: None):
            try:
                result = await generate_app_definition_llm(requirement="Inventory app with Dashboard, Analytics, Reports")
            finally:
                sys.modules.pop("llm_helper", None)
        self.assertIsNotNone(result)
        self.assertGreaterEqual(active["peak"], 2, "pages should be generated concurrently")
        self.assertLess(time.time() - started, 5)
        page_ids = [p.id for p in result.pages if not p.id.startswith("agent_")]
        self.assertEqual(page_ids[:3], ["dashboard", "analytics", "reports"])
        # colliding dataset keys across pages are aliased, never overwritten
        keys = [b["dataKey"] for p in result.pages if not p.id.startswith("agent_") for b in p.blocks if isinstance(b, dict) and b.get("dataKey")]
        self.assertEqual(len(keys), len(set(keys)))


if __name__ == "__main__":
    unittest.main()
