"""Others domain templates stay on the requested app, not manufacturing or retail."""
from __future__ import annotations

import asyncio
import unittest

from app_builder.services.dynamic_template_agent import (
    apply_dynamic_template,
    fallback_template,
)
from app_builder.services.json_app_routing import should_force_json_app_track
from app_builder.services.prd_prompt_builder import build_prd_prompts


class TestDynamicTemplateAgent(unittest.TestCase):
    def test_timesheet_expense_travel_and_resume(self):
        timesheet = fallback_template("Build a timesheet application")
        self.assertEqual(timesheet["appName"], "Timesheets")
        self.assertIn("hours", timesheet["columns"])
        self.assertNotIn("sku", timesheet["columns"])

        expense = fallback_template("Build an expense claim app")
        self.assertEqual(expense["appName"], "Expenses")
        self.assertIn("amount", expense["columns"])

        travel = fallback_template("Build a travel management app")
        self.assertEqual(travel["appName"], "Travel")
        self.assertIn("destination", travel["columns"])

        resume = fallback_template(
            "Resume reviewer. Do not invent experience. Only use information present in the resume."
        )
        self.assertEqual(resume["kind"], "review")
        self.assertIn("Do not invent experience", resume["assistantInstructions"])

    def test_template_becomes_the_app(self):
        template = fallback_template("timesheet")
        app = apply_dynamic_template({"meta": {"appName": "Old"}, "theme": {}, "pages": [], "navigation": []}, template, "timesheet")
        self.assertEqual(app["meta"]["domain"], "others")
        self.assertEqual([page["title"] for page in app["pages"]], ["Dashboard", "Timesheets", "Approvals", "Reports"])
        self.assertGreaterEqual(len(app["data"]["others_records"]), 4)
        self.assertNotIn("predict", app["meta"]["capabilities"])
        self.assertNotIn("kpi_agents", app["meta"]["capabilities"])
        timesheets = next(page for page in app["pages"] if page["id"] == "timesheets")
        approvals = next(page for page in app["pages"] if page["id"] == "approvals")
        self.assertTrue(any(block.get("type") == "dataTable" for block in timesheets["blocks"]))
        self.assertTrue(any(block.get("type") == "dataTable" for block in approvals["blocks"]))
        self.assertTrue(all(str(row.get("status") or "").lower() in {"submitted", "pending", "draft"} for row in app["data"]["others_approvals"]))
        self.assertIn("local_records", app["meta"]["capabilities"])
        self.assertEqual(app["meta"]["recordModel"]["createPageIds"], ["timesheets"])
        self.assertEqual(app["meta"]["recordModel"]["idField"], "entry_id")
        self.assertTrue(app["meta"]["authModel"]["enabled"])
        self.assertIn("app_auth", app["meta"]["capabilities"])

    def test_others_prd_does_not_use_inventory_defaults(self):
        system, user = build_prd_prompts(
            "Build a timesheet application",
            domain="others",
            template_brief="Pages:\n- Dashboard\n- Timesheets",
        )
        self.assertIn("timesheets", system.lower())
        self.assertNotIn("Total Inventory Value", system)
        self.assertIn("Timesheets", user)

    def test_manufacturing_prd_is_unchanged(self):
        plain, _ = build_prd_prompts("Build a manufacturing inventory dashboard")
        selected, _ = build_prd_prompts("Build a manufacturing inventory dashboard", domain="manufacturing")
        self.assertEqual(plain, selected)
        self.assertNotIn("timesheets, expenses, travel, resume review", selected)

    def test_others_uses_json_app(self):
        self.assertTrue(should_force_json_app_track("Build a resume reviewer", selected_domain="others"))
        self.assertFalse(should_force_json_app_track("Build a resume reviewer", selected_domain="manufacturing"))


if __name__ == "__main__":
    unittest.main()
