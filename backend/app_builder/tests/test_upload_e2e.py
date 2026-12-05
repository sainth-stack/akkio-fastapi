"""End-to-end upload pipeline: vendor scorecard, helpdesk tickets, SAP off, inventory sample."""
from __future__ import annotations

import csv
import os
import unittest


_FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def _read_csv(name: str):
    path = os.path.join(_FIXTURES, name)
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    return list(reader.fieldnames or []), rows


class TestUploadPipelineE2E(unittest.TestCase):
    def test_vendor_fixture_scorecard_e2e(self):
        from app_builder.services.generated_data_validation import validate_generated_definition
        from app_builder.services.operational_metrics_compute import apply_source_data_pipeline
        from app_builder.services.prompt_source_upload import apply_uploaded_source
        from app_builder.schemas.app_definition import AppDefinition

        columns, rows = _read_csv("manufacturing_vendor_management.csv")
        upload = {"filename": "manufacturing_vendor_management.csv", "columns": columns, "rows": rows}
        req = "Manufacturing vendor management — upload only, predict"
        out = apply_uploaded_source(
            {"meta": {"appName": "Vendors", "generatedBy": "llm"}, "pages": [], "navigation": [], "data": {}},
            upload,
            requirement=req,
        )
        piped = apply_source_data_pipeline(out, requirement=req, seed_if_empty=False, recompute_from_source=True)
        bag = piped.get("data") or {}

        self.assertEqual(str((piped.get("meta") or {}).get("dataTruth")), "upload")
        self.assertEqual(len(bag.get("source_uploaded_template") or []), 10)
        high = str((bag.get("kpis_dashboard") or {}).get("high_risk_count"))
        self.assertEqual(high, "3")
        total_spend = sum(int(r.get("spend") or 0) for r in bag["source_uploaded_template"])
        self.assertGreater(total_spend, 30_000_000)

        pages = piped.get("pages") or []
        self.assertTrue(any(p.get("id") == "analytics" for p in pages if isinstance(p, dict)))
        block_types = {
            b.get("type")
            for p in pages
            for b in (p.get("blocks") or [])
            if isinstance(p, dict) and isinstance(b, dict)
        }
        self.assertIn("kpiRow", block_types)
        self.assertTrue(block_types & {"barChart", "pieChart", "lineChart"})

        validate_generated_definition(
            AppDefinition.model_validate({**piped, "mock": bag})
        )

    def test_tickets_xlsx_e2e(self):
        import pandas as pd
        from app_builder.services.operational_metrics_compute import apply_source_data_pipeline
        from app_builder.services.prompt_source_upload import apply_uploaded_source
        from app_builder.services.sap_similar_tickets import should_seed_sap_tickets

        path = os.path.join(_REPO_ROOT, "tickets.xlsx")
        self.assertTrue(os.path.isfile(path))
        df = pd.read_excel(path).fillna("")
        columns = [str(c) for c in df.columns]
        rows = df.to_dict(orient="records")
        upload = {"filename": "tickets.xlsx", "columns": columns, "rows": rows}
        req = "IT helpdesk uploaded file no SAP"
        out = apply_uploaded_source(
            {"meta": {"appName": "Desk", "domain": "support"}, "pages": [], "navigation": [], "data": {}},
            upload,
            requirement=req,
        )
        self.assertFalse(should_seed_sap_tickets(out, requirement=req))
        piped = apply_source_data_pipeline(out, requirement=req, seed_if_empty=False, recompute_from_source=True)
        bag = piped.get("data") or {}

        self.assertEqual(str((bag.get("kpis_dashboard") or {}).get("total_tickets")), "60")
        trend = bag.get("chart_analytics_volume_trend") or []
        self.assertGreaterEqual(len(trend), 3)
        self.assertEqual(sum(p.get("ticket_count", 0) for p in trend), 60.0)

        analytics = next((p for p in piped.get("pages") or [] if p.get("id") == "analytics"), None)
        self.assertIsNotNone(analytics)
        has_line = any(b.get("type") == "lineChart" for b in analytics.get("blocks") or [])
        self.assertTrue(has_line, "Analytics must include volume trend line chart")

    def test_inventory_sample_csv_profiles(self):
        from app_builder.services.data_profile import profile_columns
        from app_builder.services.prompt_source_upload import _field_name, _records_from_rows

        sample = os.path.join(_REPO_ROOT, "samples", "sample-material-inventory.csv")
        if not os.path.isfile(sample):
            self.skipTest("sample-material-inventory.csv not in repo")
        with open(sample, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            raw_rows = list(reader)
            columns = list(reader.fieldnames or [])
        used: set = set()
        fields = [_field_name(c, used, i) for i, c in enumerate(columns)]
        column_defs = [{"field": f, "header": h, "type": "string"} for f, h in zip(fields, columns)]
        rows = _records_from_rows(columns, raw_rows)
        profile = profile_columns(rows, column_defs)
        self.assertEqual(profile.get("domain"), "inventory")
        self.assertIn(profile.get("blueprint"), ("scorecard", "explorer"))

    def test_helpdesk_prompt_does_not_want_sap(self):
        from app_builder.services.sap_similar_tickets import wants_sap_similar_tickets

        self.assertFalse(
            wants_sap_similar_tickets("", "IT service desk from uploaded tickets.xlsx no SAP")
        )
        self.assertFalse(
            wants_sap_similar_tickets("", "helpdesk dashboard with service desk KPIs")
        )
