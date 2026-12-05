import os
import unittest


class TestUploadDrivenTickets(unittest.TestCase):
    def _tickets_xlsx_path(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        path = os.path.join(root, "tickets.xlsx")
        if not os.path.isfile(path):
            path = os.path.join(os.path.dirname(root), "tickets.xlsx")
        return path

    def test_tickets_xlsx_support_pipeline(self):
        import pandas as pd
        from app_builder.services.data_profile import profile_columns
        from app_builder.services.operational_metrics_compute import apply_source_data_pipeline
        from app_builder.services.prompt_source_upload import apply_uploaded_source
        from app_builder.services.ticket_analytics import is_support_ticket_profile

        path = self._tickets_xlsx_path()
        self.assertTrue(os.path.isfile(path), msg=f"missing {path}")
        df = pd.read_excel(path).fillna("")
        columns = [str(c) for c in df.columns]
        rows = df.to_dict(orient="records")

        upload = {"filename": "tickets.xlsx", "columns": columns, "rows": rows}
        req = (
            "IT service desk from uploaded file. Dashboard, Data, Analytics trends. "
            "No SAP, no demo data."
        )
        defn = {
            "meta": {"appName": "Helpdesk", "domain": "support", "generatedBy": "llm"},
            "pages": [],
            "navigation": [],
            "data": {},
        }
        out = apply_uploaded_source(defn, upload, requirement=req)
        profile = out["meta"].get("dataProfile") or {}
        self.assertTrue(is_support_ticket_profile(profile))
        self.assertEqual(profile.get("blueprint"), "support_tickets")
        self.assertNotIn("asset_tag", profile.get("measures") or [])
        self.assertIn("status", profile.get("categories") or [])
        self.assertEqual(profile.get("dateField"), "created_at")

        piped = apply_source_data_pipeline(
            out, requirement=req, seed_if_empty=False, recompute_from_source=True
        )
        bag = piped.get("data") or {}
        self.assertEqual(len(bag.get("source_uploaded_template") or []), 60)

        kpis = bag.get("kpis_dashboard") or {}
        self.assertEqual(str(kpis.get("total_tickets")).replace(",", ""), "60")
        self.assertIn("resolution_rate_pct", kpis)

        trend = bag.get("chart_analytics_volume_trend") or []
        self.assertGreaterEqual(len(trend), 3, msg="expected weekly/monthly volume buckets")
        self.assertIn("ticket_count", trend[0])

        pie = bag.get("chart_dashboard_by_status") or []
        self.assertGreaterEqual(len(pie), 2)

        caps = (piped.get("meta") or {}).get("capabilities") or []
        self.assertNotIn("sap_similar_tickets", caps)
        self.assertFalse(
            isinstance(bag.get("source_sap_tickets"), list) and bag.get("source_sap_tickets")
        )

    def test_profile_columns_ticket_roles(self):
        from app_builder.services.data_profile import profile_columns
        from app_builder.services.prompt_source_upload import _field_name, _records_from_rows

        columns = ["ticket_id", "status", "priority", "created_at", "asset_tag"]
        used: set = set()
        fields = [_field_name(c, used, i) for i, c in enumerate(columns)]
        column_defs = [{"field": f, "header": h, "type": "string"} for f, h in zip(fields, columns)]
        rows = _records_from_rows(
            columns,
            [
                {
                    "ticket_id": "T-1",
                    "status": "open",
                    "priority": "high",
                    "created_at": "2026-10-01 12:00",
                    "asset_tag": "LAP-1",
                }
            ],
        )
        p = profile_columns(rows, column_defs)
        roles = {c["field"]: c["role"] for c in p["columns"]}
        self.assertEqual(roles.get("ticket_id"), "identifier")
        self.assertEqual(roles.get("status"), "category")
        self.assertEqual(p.get("blueprint"), "support_tickets")


if __name__ == "__main__":
    unittest.main()