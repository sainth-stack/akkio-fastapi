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
        self.assertGreater(int(str(kpis.get("tickets_open", "0")).replace(",", "") or 0), 0)
        self.assertGreater(int(str(kpis.get("tickets_closed", "0")).replace(",", "") or 0), 0)
        self.assertNotEqual(str(kpis.get("resolution_rate_pct")), "0.0%")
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

    def test_llm_wrong_charts_rebound_to_support_layout(self):
        import pandas as pd
        from app_builder.services.prompt_source_upload import apply_uploaded_source

        path = self._tickets_xlsx_path()
        df = pd.read_excel(path).fillna("")
        columns = [str(c) for c in df.columns]
        rows = df.to_dict(orient="records")
        upload = {"filename": "tickets.xlsx", "columns": columns, "rows": rows}
        req = (
            "Customer support monitoring from upload. Pages: Dashboard, Analytics, and observability. "
            "Use only uploaded rows."
        )
        defn = {
            "meta": {"appName": "Support", "generatedBy": "llm"},
            "navigation": [
                {"label": "Dashboard", "path": "/", "pageId": "dashboard"},
                {"label": "Analytics", "path": "/analytics", "pageId": "analytics"},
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
                                {"label": "Total tickets", "valueKey": "total_tickets"},
                                {"label": "Open / in progress", "valueKey": "tickets_open"},
                            ],
                        },
                        {
                            "type": "lineChart",
                            "title": "Total number of support tickets over time",
                            "dataKey": "chart_dashboard_fake_trend",
                            "xAxisKey": "period",
                            "series": [{"dataKey": "value", "name": "Tickets"}],
                        },
                        {
                            "type": "barChart",
                            "title": "Average response time by support agent",
                            "dataKey": "chart_dashboard_response_time",
                            "xAxisKey": "assigned_agent",
                            "series": [{"dataKey": "response_time", "name": "Hours"}],
                        },
                    ],
                },
                {
                    "id": "analytics",
                    "title": "Analytics",
                    "blocks": [
                        {
                            "type": "pieChart",
                            "title": "Distribution of ticket categories",
                            "dataKey": "chart_analytics_wrong_pie",
                            "categoryKey": "status",
                        }
                    ],
                },
            ],
            "data": {},
        }
        out = apply_uploaded_source(defn, upload, requirement=req)
        dash = next(p for p in out["pages"] if p.get("id") == "dashboard")
        keys = {b.get("dataKey") for b in dash.get("blocks") or [] if isinstance(b, dict)}
        self.assertIn("chart_dashboard_by_status", keys)
        self.assertIn("chart_dashboard_by_priority", keys)
        self.assertNotIn("chart_dashboard_fake_trend", keys)
        self.assertNotIn("chart_dashboard_response_time", keys)
        analytics = next(p for p in out["pages"] if p.get("id") == "analytics")
        akeys = {b.get("dataKey") for b in analytics.get("blocks") or [] if isinstance(b, dict)}
        self.assertIn("chart_analytics_volume_trend", akeys)
        self.assertNotIn("chart_analytics_wrong_pie", akeys)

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