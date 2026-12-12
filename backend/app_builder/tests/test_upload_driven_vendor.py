import csv
import os
import unittest


class TestUploadDrivenVendor(unittest.TestCase):
    def _load_vendor_csv(self):
        root = os.path.dirname(__file__)
        candidates = [
            os.path.join(root, "fixtures", "manufacturing_vendor_management.csv"),
            os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(root))), "manufacturing_vendor_management.csv"),
        ]
        path = next((p for p in candidates if os.path.isfile(p)), candidates[0])
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
        columns = list(reader.fieldnames or [])
        return columns, rows

    def test_vendor_csv_scorecard_pipeline(self):
        from app_builder.services.operational_metrics_compute import apply_source_data_pipeline
        from app_builder.services.prompt_source_upload import apply_uploaded_source, parse_tabular_bytes

        columns, rows = self._load_vendor_csv()
        self.assertEqual(len(rows), 10)
        upload = {"filename": "manufacturing_vendor_management.csv", "columns": columns, "rows": rows}
        defn = {
            "meta": {"appName": "Vendors", "domain": "manufacturing", "generatedBy": "llm"},
            "navigation": [],
            "pages": [],
            "data": {},
        }
        req = "Manufacturing vendor management dashboard with KPIs, charts, analytics, and predict"
        out = apply_uploaded_source(defn, upload, requirement=req)
        self.assertEqual(out["meta"].get("dataModel"), "upload_profile_v1")
        profile = out["meta"].get("dataProfile") or {}
        self.assertEqual(profile.get("blueprint"), "scorecard")
        self.assertEqual(profile.get("domain"), "vendor")
        self.assertIn("spend", profile.get("measures") or [])

        piped = apply_source_data_pipeline(out, requirement=req, seed_if_empty=False, recompute_from_source=True)
        bag = piped.get("data") or {}
        source = bag.get("source_uploaded_template") or []
        self.assertEqual(len(source), 10)
        self.assertEqual(source[0].get("vendor_id"), "VND-1001")

        kpis = bag.get("kpis_dashboard") or {}
        self.assertIn("total_primary_spend", kpis)
        spend_txt = str(kpis.get("total_primary_spend") or "")
        self.assertIn("M", spend_txt)
        self.assertIn("high_risk_count", kpis)
        self.assertEqual(str(kpis.get("high_risk_count")), "3")

        chart_keys = [k for k in bag if str(k).startswith("chart_")]
        self.assertTrue(chart_keys, msg=f"expected chart datasets, got keys={list(bag.keys())[:25]}")
        self.assertTrue(
            any(isinstance(bag.get(k), list) and len(bag[k]) >= 2 for k in chart_keys),
            msg="at least one chart should have 2+ slices/categories",
        )

        predict = (piped.get("meta") or {}).get("predictConfig") or {}
        fields = {f["key"] for f in predict.get("fields") or []}
        self.assertTrue({"spend", "on_time_delivery_pct", "defect_rate_pct"} & fields)

    def test_runtime_csv_reupload_single_source(self):
        from app_builder.services.data_import_service import merge_upload_bytes
        from app_builder.services.prompt_source_upload import SOURCE_KEY, apply_uploaded_source

        columns, rows = self._load_vendor_csv()
        upload = {"filename": "manufacturing_vendor_management.csv", "columns": columns, "rows": rows[:5]}
        defn = apply_uploaded_source(
            {"meta": {"appName": "Vendors"}, "pages": [], "navigation": [], "data": {}},
            upload,
            requirement="vendor",
        )
        raw = b"vendor_id,vendor_name,spend,on_time_delivery_pct,defect_rate_pct,risk_level\n"
        raw += b"X-1,Test Co,1000000,99.0,0.5,Low\n"
        updated, summary = merge_upload_bytes(defn, filename="any_name.csv", raw=raw)
        self.assertIn(SOURCE_KEY, summary["updatedKeys"])
        self.assertEqual(summary["rowCount"], 1)
        live = (updated.get("data") or {}).get(SOURCE_KEY) or []
        self.assertEqual(live[0].get("vendor_id"), "X-1")

    def test_partial_llm_pages_get_data_analytics_predict(self):
        """LLM often ships only scorecard + predict — upload pipeline must fill Data/Analytics."""
        from app_builder.services.prompt_source_upload import apply_uploaded_source

        columns, rows = self._load_vendor_csv()
        upload = {"filename": "manufacturing_vendor_management.csv", "columns": columns, "rows": rows}
        defn = {
            "meta": {"appName": "Manufacturing Vendor", "domain": "manufacturing", "generatedBy": "llm"},
            "navigation": [
                {"label": "Dashboard", "path": "/", "pageId": "vendor_scorecard"},
                {"label": "Predict", "path": "/predict", "pageId": "predict"},
            ],
            "pages": [
                {
                    "id": "vendor_scorecard",
                    "title": "Vendor Scorecard",
                    "blocks": [
                        {
                            "type": "kpiRow",
                            "dataKey": "kpis_vendor_scorecard",
                            "items": [{"label": "Records", "valueKey": "total_records"}],
                        },
                        {
                            "type": "barChart",
                            "title": "Spend",
                            "dataKey": "chart_dashboard_by_vendor_name",
                            "xAxisKey": "vendor_name",
                            "series": [{"dataKey": "spend", "name": "Spend"}],
                        },
                        {
                            "type": "dataTable",
                            "title": "Uploaded data",
                            "dataKey": "source_uploaded_template",
                            "columns": [{"field": c, "header": c} for c in columns],
                        },
                    ],
                },
                {
                    "id": "predict",
                    "title": "Predict",
                    "blocks": [{"type": "text", "content": "", "hidden": True}],
                },
            ],
            "data": {},
        }
        req = (
            "Build a manufacturing vendor management dashboard from the uploaded file. "
            "Use only uploaded rows. KPIs, charts, full vendor table, Analytics, and Predict."
        )
        out = apply_uploaded_source(defn, upload, requirement=req)
        ids = {str(p.get("id") or "") for p in out.get("pages") or [] if isinstance(p, dict)}
        self.assertIn("vendor_scorecard", ids)
        self.assertIn("data", ids)
        self.assertIn("analytics", ids)
        self.assertIn("predict", ids)
        nav_ids = [str(n.get("pageId") or "") for n in out.get("navigation") or [] if isinstance(n, dict)]
        self.assertEqual(nav_ids[0], "vendor_scorecard")
        self.assertIn("data", nav_ids)
        self.assertIn("analytics", nav_ids)
        self.assertIn("predict", nav_ids)
        analytics = next(p for p in out["pages"] if p.get("id") == "analytics")
        self.assertTrue(
            any(
                isinstance(b, dict) and b.get("type") in ("barChart", "pieChart", "lineChart")
                for b in analytics.get("blocks") or []
            )
        )
        data_page = next(p for p in out["pages"] if p.get("id") == "data")
        self.assertTrue(
            any(isinstance(b, dict) and b.get("type") == "dataTable" for b in data_page.get("blocks") or [])
        )


if __name__ == "__main__":
    unittest.main()