"""Chat updates on data.json apps, and the policy document created when none was uploaded."""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from unittest import mock

from app_builder.schemas.app_definition import AppDefinition
from app_builder.services.app_data_rag import generate_policy_document
from app_builder.services.json_app_edits import EditError, apply_edit, apply_edits
from app_builder.services.json_app_update import DATA_JSON, run_json_app_update
from app_builder.services.operational_metrics_compute import apply_source_data_pipeline
from app_builder.services.prompt_rag_upload import apply_rag_upload_to_definition, uploaded_rag_chunks
from app_builder.services.prompt_source_upload import apply_uploaded_source
from app_builder.services.template_app_data import app_data_dict_from_definition

REQ = "Manufacturing Inventory Management. Screens: 1. Dashboard 2. Analytics"
ROWS = [
    {"material": "Steel", "warehouse": "WH-01", "stock_qty": 100, "reorder_level": 50, "unit_cost": 10, "month": "2026-01"},
    {"material": "Copper", "warehouse": "WH-02", "stock_qty": 20, "reorder_level": 40, "unit_cost": 5, "month": "2026-02"},
    {"material": "Bolts", "warehouse": "WH-02", "stock_qty": 10, "reorder_level": 30, "unit_cost": 2, "month": "2026-03"},
    {"material": "Seals", "warehouse": "WH-03", "stock_qty": 60, "reorder_level": 20, "unit_cost": 1, "month": "2026-04"},
]
LOW = [{"field": "stock_qty", "op": "lt", "value_field": "reorder_level"}]
AGENT = {"op": "add_agent", "name": "Reorder Agent", "purpose": "Flags items under their reorder level.", "filters": LOW}
KPI = {"op": "add_kpi", "label": "Stock Value", "aggregate": "sum", "field": "stock_qty", "multiply_by": "unit_cost", "format": "usd"}


def _app():
    defn = {
        "meta": {"appName": "Stock", "domain": "manufacturing", "requirement": REQ},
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
    upload = {"filename": "stock.csv", "columns": list(ROWS[0]), "rows": ROWS}
    out = apply_uploaded_source(defn, upload, requirement=REQ)
    return app_data_dict_from_definition(AppDefinition.model_validate(out))


def _kpi_value(defn, label):
    for page in defn["pages"]:
        for block in page["blocks"]:
            for item in block.get("items") or []:
                if item["label"] == label:
                    return defn["data"][block["dataKey"]][item["valueKey"]]
    return None


class _Llm:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        return type("R", (), {"content": self.replies.pop(0)})()


class TestJsonAppEdits(unittest.TestCase):
    def test_agent_and_kpi_are_added_with_values_from_the_rows(self):
        before = _app()
        out, messages, failed = apply_edits(before, [AGENT, KPI])
        self.assertEqual(failed, [])
        self.assertEqual(len(messages), 2)
        self.assertIn("Reorder Agent", [n["label"] for n in out["navigation"]])
        page = next(p for p in out["pages"] if p["title"] == "Reorder Agent")
        table = next(b for b in page["blocks"] if b["type"] == "dataTable")
        self.assertEqual([r["material"] for r in out["data"][table["dataKey"]]], ["Copper", "Bolts"])
        self.assertIn("1.2", _kpi_value(out, "Stock Value"))  # 1000 + 100 + 20 + 60 = 1,180
        self.assertNotIn("Reorder Agent", [n["label"] for n in before["navigation"]])
        self.assertEqual(
            [a["name"] for a in before["meta"]["agents"]],
            [a["name"] for a in out["meta"]["agents"] if a["name"] != "Reorder Agent"],
        )

    def test_edits_survive_a_full_recompute(self):
        rename = {"op": "rename", "target": "agent", "from": "Reorder Agent", "to": "Refill Agent"}
        out, _, failed = apply_edits(_app(), [AGENT, KPI, rename])
        self.assertEqual(failed, [])
        again = apply_source_data_pipeline(json.loads(json.dumps(out)), requirement=REQ)
        again = app_data_dict_from_definition(AppDefinition.model_validate(again))
        labels = [n["label"] for n in again["navigation"]]
        self.assertEqual(labels.count("Refill Agent"), 1)
        self.assertNotIn("Reorder Agent", labels)
        self.assertEqual(_kpi_value(again, "Stock Value"), _kpi_value(out, "Stock Value"))
        self.assertEqual(len(again["meta"]["chatEdits"]), 3)

    def test_unknown_column_and_text_threshold_are_rejected(self):
        with self.assertRaisesRegex(EditError, "no column 'defects'"):
            apply_edit(_app(), {"op": "add_kpi", "label": "Defects", "aggregate": "sum", "field": "defects"})
        bad = [{"field": "stock_qty", "op": "lt", "value": "low"}]
        with self.assertRaisesRegex(EditError, "not a number"):
            apply_edit(_app(), {"op": "add_kpi", "label": "Low", "aggregate": "count", "filters": bad})

    def test_column_name_as_filter_value_compares_columns(self):
        loose = [{"field": "stock_qty", "op": "lt", "value": "reorder_level"}]
        out, _ = apply_edit(_app(), {"op": "add_kpi", "label": "Short Items", "aggregate": "count", "filters": loose})
        self.assertEqual(_kpi_value(out, "Short Items"), "2")


class TestJsonAppUpdate(unittest.TestCase):
    def _run(self, llm, **kwargs):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, DATA_JSON)
            os.makedirs(os.path.dirname(path))
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(_app(), fh)
            with mock.patch("app_builder.services.file_writer.write_project_file") as write:
                result = asyncio.run(run_json_app_update(
                    project_name="p", project_root=root, user_request="change it", llm=llm,
                    rebuild=lambda *_: (True, ""), **kwargs,
                ))
            return result, write

    def test_request_updates_data_json(self):
        reply = json.dumps({"operations": [{**AGENT, "supported": True}, {**KPI, "supported": True}]})
        result, write = self._run(_Llm(f"```json\n{reply}\n```"))
        self.assertEqual(result["status"], "success")
        self.assertTrue(result["preview_rebuilt"])
        self.assertIn("Reorder Agent", result["updated_code_dict"][DATA_JSON])
        self.assertEqual(write.call_count, 1)

    def test_unsupported_metric_changes_nothing_and_says_so(self):
        op = {**KPI, "label": "Customer Churn", "supported": False}
        result, write = self._run(_Llm(json.dumps({"operations": [op]})))
        self.assertEqual(result["status"], "error")
        self.assertIn("Customer Churn", result["message"])
        write.assert_not_called()

    def test_rejected_operation_gets_one_correction(self):
        wrong = {**KPI, "field": "quantity"}
        llm = _Llm(json.dumps({"operations": [wrong]}), json.dumps({"operations": [KPI]}))
        result, _ = self._run(llm)
        self.assertEqual(result["status"], "success")
        self.assertEqual(len(llm.calls), 2)
        self.assertEqual(result["not_done"], [])

    def test_project_without_data_json_is_left_to_the_other_path(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertIsNone(asyncio.run(run_json_app_update(
                project_name="p", project_root=root, user_request="x", llm=_Llm(),
            )))


class TestPolicyDocument(unittest.TestCase):
    def test_policy_is_created_then_revised(self):
        llm = _Llm("Inventory Policy\n\nOriginal text", "Inventory Policy\n\nCFO approves")
        first = asyncio.run(generate_policy_document("Inventory app", domain="manufacturing", llm=llm))
        self.assertTrue(first["generated"])
        self.assertEqual(first["filename"], "Manufacturing_Inventory_Policy.txt")
        second = asyncio.run(generate_policy_document(
            "Inventory app", domain="manufacturing", previous_text=first["text"], feedback="CFO approves", llm=llm,
        ))
        self.assertIn("CFO", second["text"])
        sent = [m.content for m in llm.calls[1]]
        self.assertTrue(any("Original text" in m for m in sent))
        self.assertTrue(any("CFO approves" in m for m in sent))

    def test_generated_policy_is_labelled_in_the_app(self):
        doc = {"filename": "P.txt", "text": "Title\n\nBody", "chunks": ["Title\n\nBody"], "generated": True}
        out = apply_rag_upload_to_definition(_app(), doc)
        self.assertEqual(out["meta"]["ragSource"], "generated")
        self.assertIn("AI-generated policy", uploaded_rag_chunks(out)[0][1])
        self.assertTrue(any(page.get("id") == "policy" for page in out["pages"]))
        self.assertTrue(any(item.get("pageId") == "policy" for item in out["navigation"]))


if __name__ == "__main__":
    unittest.main()
