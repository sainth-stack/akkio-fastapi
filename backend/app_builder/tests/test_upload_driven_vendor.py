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
        # Predict exposes uploaded numeric columns for target selection.
        self.assertTrue({"spend", "on_time_delivery_pct", "defect_rate_pct"} & fields)
        dash = next(p for p in piped["pages"] if p.get("id") == "dashboard")
        kpi = next(b for b in dash["blocks"] if b.get("type") == "kpiRow")
        self.assertTrue(len(kpi.get("items") or []) >= 3)
        nav_ids = [n.get("pageId") for n in piped.get("navigation") or []]
        self.assertEqual([i for i in nav_ids if not str(i).startswith("agent_")], ["dashboard", "analytics", "predict"])
        # one AI agent per Dashboard KPI, grouped in the sidebar
        agent_nav = [n for n in piped["navigation"] if str(n.get("pageId")).startswith("agent_")]
        self.assertEqual(len(agent_nav), len(kpi.get("items") or []))
        self.assertTrue(all(n.get("group") == "AI Agents" for n in agent_nav))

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
        """Junk LLM nav/pages are stripped; prompt screens + KPIs + Trend charts win."""
        from app_builder.services.prompt_source_upload import apply_uploaded_source

        columns, rows = self._load_vendor_csv()
        upload = {"filename": "manufacturing_vendor_management.csv", "columns": columns, "rows": rows}
        defn = {
            "meta": {"appName": "Manufacturing Vendor", "domain": "manufacturing", "generatedBy": "llm"},
            "navigation": [
                {"label": "Dashboard", "path": "/", "pageId": "exact_names"},
                {"label": "Order):", "path": "/order", "pageId": "order"},
                {"label": "Predict", "path": "/predict", "pageId": "predict"},
            ],
            "pages": [
                {
                    "id": "exact_names",
                    "title": "(exact names",
                    "blocks": [
                        {
                            "type": "kpiRow",
                            "dataKey": "kpis_dashboard",
                            "items": [
                                {"label": "Average On-Time Delivery (OTD %)", "valueKey": "on_time_delivery_pct"},
                                {"label": "Average Defect Rate (%)", "valueKey": "defect_rate_pct"},
                                {"label": "Total Procurement Spend (₹ Lakh)", "valueKey": "annual_spend_inr_lakh"},
                                {"label": "Records", "valueKey": "total_records"},
                            ],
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
                    "id": "order",
                    "title": "Order):",
                    "blocks": [{"type": "text", "content": "", "hidden": True}],
                },
                {
                    "id": "predict",
                    "title": "Predict",
                    "blocks": [
                        {
                            "type": "dataTable",
                            "title": "Predict records",
                            "dataKey": "uploaded_table_3",
                            "columns": [{"field": c, "header": c} for c in columns],
                        }
                    ],
                },
            ],
            "data": {},
        }
        req = (
            "Build a manufacturing vendor scorecard app from the uploaded vendors.csv only.\n\n"
            "Screens (exact names and order):\n"
            "1. Dashboard\n2. Analytics\n3. Predict\n4. Observability\n\n"
            "Dashboard — only these 3 KPIs (from uploaded rows only):\n"
            "1. Average On-Time Delivery (OTD %) — avg of on_time_delivery_pct\n"
            "2. Average Defect Rate (%) — avg of defect_rate_pct\n"
            "3. Total Procurement Spend (₹ Lakh) — sum of annual_spend_inr_lakh\n\n"
            "Also include the full vendor table with all uploaded columns.\n\n"
            "Analytics — only these 3 charts (no other charts, no KPI row):\n"
            "1. On-Time Delivery (OTD %) Trend by Vendor Category — compare delivery performance across vendor categories.\n"
            "2. Defect Rate (%) Trend by Vendor Category — compare quality performance across vendor categories.\n"
            "3. Procurement Spend Trend by Vendor Risk Level — compare procurement spend across Low, Medium, and High-risk vendors.\n\n"
            "Predict:\n- What-if on on_time_delivery_pct, defect_rate_pct, and annual_spend_inr_lakh.\n\n"
            "Observability:\n- Track prompts, outputs, tokens, and model cost.\n"
        )
        out = apply_uploaded_source(defn, upload, requirement=req)
        ids = {str(p.get("id") or "") for p in out.get("pages") or [] if isinstance(p, dict)}
        # Prompt screens only — no auto Data page / junk nav.
        self.assertIn("dashboard", ids)
        self.assertIn("analytics", ids)
        self.assertIn("predict", ids)
        self.assertIn("observability", ids)
        self.assertNotIn("data", ids)
        self.assertNotIn("exact_names", ids)
        self.assertNotIn("order", ids)
        nav_ids = [str(n.get("pageId") or "") for n in out.get("navigation") or [] if isinstance(n, dict)]
        self.assertEqual(nav_ids, ["dashboard", "analytics", "predict", "observability"])
        dash = next(p for p in out["pages"] if p.get("id") == "dashboard")
        kpi = next(b for b in dash["blocks"] if b.get("type") == "kpiRow")
        self.assertEqual(len(kpi.get("items") or []), 3)
        dash_charts = [
            b
            for b in dash.get("blocks") or []
            if isinstance(b, dict) and b.get("type") in ("barChart", "pieChart", "lineChart")
        ]
        self.assertEqual(len(dash_charts), 3)
        self.assertTrue(
            any(isinstance(b, dict) and b.get("type") == "dataTable" for b in dash.get("blocks") or [])
        )
        analytics = next(p for p in out["pages"] if p.get("id") == "analytics")
        chart_titles = [
            str(b.get("title") or "")
            for b in analytics.get("blocks") or []
            if isinstance(b, dict) and b.get("type") in ("barChart", "pieChart", "lineChart")
        ]
        self.assertEqual(len(chart_titles), 3)
        self.assertTrue(all("trend" in t.lower() for t in chart_titles))
        predict = next(p for p in out["pages"] if p.get("id") == "predict")
        self.assertFalse(
            any(isinstance(b, dict) and b.get("type") == "dataTable" for b in predict.get("blocks") or [])
        )
        pc = (out.get("meta") or {}).get("predictConfig") or {}
        predict_keys = {f.get("key") for f in pc.get("fields") or []}
        # All uploaded columns (numeric + categorical), not KPI aggregates.
        self.assertTrue({"on_time_delivery_pct", "defect_rate_pct"} <= predict_keys)
        self.assertTrue({"spend", "annual_spend_inr_lakh"} & predict_keys)
        self.assertTrue({"vendor_name", "risk_level", "category"} & predict_keys)
        self.assertNotIn("avg_on_time_delivery_pct", predict_keys)
        analytics = next(p for p in out["pages"] if p.get("id") == "analytics")
        a_types = [
            b.get("type")
            for b in analytics.get("blocks") or []
            if isinstance(b, dict) and b.get("type") in ("barChart", "lineChart", "pieChart")
        ]
        self.assertEqual(a_types, ["lineChart", "lineChart", "lineChart"])

    def test_inventory_analytics_charts_without_trend_word(self):
        """Inventory prompts name charts without 'Trend' — Analytics must still get 3 line charts."""
        from app_builder.services.prompt_source_upload import apply_uploaded_source

        columns = [
            "Date",
            "Item ID",
            "Material",
            "Category",
            "Stock Qty",
            "Reorder Level",
            "Unit Cost (INR)",
            "Lead Time (Days)",
            "Warehouse",
        ]
        rows = [
            {
                "Date": "2024-01-01",
                "Item ID": "SKU-1",
                "Material": "Steel Rod",
                "Category": "Raw",
                "Stock Qty": "40",
                "Reorder Level": "50",
                "Unit Cost (INR)": "120",
                "Lead Time (Days)": "7",
                "Warehouse": "WH-A",
            },
            {
                "Date": "2024-01-02",
                "Item ID": "SKU-2",
                "Material": "Copper Wire",
                "Category": "Electrical",
                "Stock Qty": "200",
                "Reorder Level": "80",
                "Unit Cost (INR)": "45",
                "Lead Time (Days)": "4",
                "Warehouse": "WH-B",
            },
        ]
        upload = {"filename": "inventory.csv", "columns": columns, "rows": rows}
        defn = {
            "meta": {"appName": "Inventory", "domain": "manufacturing", "generatedBy": "llm"},
            "navigation": [
                {"label": "Dashboard", "path": "/", "pageId": "dashboard"},
                {"label": "Analytics", "path": "/analytics", "pageId": "analytics"},
                {"label": "Predict", "path": "/predict", "pageId": "predict"},
                {"label": "Observability", "path": "/observability", "pageId": "observability"},
            ],
            "pages": [
                {"id": "dashboard", "title": "Dashboard", "blocks": []},
                {"id": "analytics", "title": "Analytics", "blocks": []},
                {"id": "predict", "title": "Predict", "blocks": []},
                {"id": "observability", "title": "Observability", "blocks": []},
            ],
            "data": {},
        }
        req = (
            "Build an inventory app from the uploaded CSV only.\n\n"
            "Screens (exact names and order):\n"
            "1. Dashboard\n2. Analytics\n3. Predict\n4. Observability\n\n"
            "Dashboard — only these 3 KPIs (from uploaded rows only):\n"
            "1. Items Below Reorder Level (count where Stock Qty < Reorder Level)\n"
            "2. Total Inventory Value (₹) (sum of Stock Qty × Unit Cost (INR))\n"
            "3. Total Inventory Items\n\n"
            "Analytics — only these 3 charts (no other charts, no KPI row):\n"
            "1. Stock Quantity vs Reorder Level by Material.\n"
            "2. Inventory Value by Category.\n"
            "3. Average Lead Time by Warehouse.\n\n"
            "Predict:\n- What-if on Stock Qty and Reorder Level.\n\n"
            "Observability:\n- Track prompts, outputs, tokens, and model cost.\n"
        )
        out = apply_uploaded_source(defn, upload, requirement=req)
        analytics = next(p for p in out["pages"] if p.get("id") == "analytics")
        charts = [
            b
            for b in analytics.get("blocks") or []
            if isinstance(b, dict) and b.get("type") in ("barChart", "lineChart", "pieChart")
        ]
        self.assertEqual(len(charts), 3, msg=f"expected 3 analytics charts, got {charts}")
        self.assertEqual([b.get("type") for b in charts], ["lineChart", "lineChart", "lineChart"])
        titles = [str(b.get("title") or "").lower() for b in charts]
        self.assertTrue(all("trend" in t for t in titles), msg=f"every Analytics title needs Trend: {titles}")
        self.assertTrue(any("stock" in t and "reorder" in t for t in titles))
        self.assertTrue(any("value" in t and "categor" in t for t in titles))
        self.assertTrue(any("lead time" in t for t in titles))
        stock_chart = next(b for b in charts if "reorder" in str(b.get("title") or "").lower())
        series_keys = {
            str(s.get("dataKey") or "")
            for s in (stock_chart.get("series") or [])
            if isinstance(s, dict)
        }
        self.assertTrue({"stock_qty", "reorder_level"} <= series_keys)

    def test_prd_plain_kpi_lines_not_ticket_template(self):
        """PRD Dashboard KPIs without bullets must win; ticket widgets must not appear."""
        from app_builder.services.prompt_source_upload import apply_uploaded_source

        columns = [
            "Date",
            "Item ID",
            "Material",
            "Category",
            "Stock Qty",
            "Reorder Level",
            "Unit Cost (INR)",
            "Warehouse",
        ]
        rows = [
            {
                "Date": "2024-01-01",
                "Item ID": "SKU-1",
                "Material": "Steel",
                "Category": "Raw",
                "Stock Qty": "100",
                "Reorder Level": "50",
                "Unit Cost (INR)": "10",
                "Warehouse": "WH-A",
            }
        ]
        upload = {"filename": "inventory.csv", "columns": columns, "rows": rows}
        defn = {
            "meta": {"appName": "Workspace", "domain": "manufacturing"},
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
                                {"label": "Open / In Progress", "valueKey": "tickets_open"},
                                {"label": "Resolved / Closed", "valueKey": "tickets_closed"},
                            ],
                        },
                        {
                            "type": "pieChart",
                            "title": "Tickets by status",
                            "dataKey": "chart_dashboard_by_status",
                        },
                    ],
                },
                {
                    "id": "analytics",
                    "title": "Analytics",
                    "blocks": [
                        {
                            "type": "barChart",
                            "title": "Tickets by category",
                            "dataKey": "chart_analytics_by_category",
                            "xAxisKey": "category",
                            "series": [{"dataKey": "ticket_count", "name": "Tickets"}],
                        }
                    ],
                },
            ],
            "data": {},
        }
        prd = (
            "### Dashboard\n"
            "**KPIs:**\n\n"
            "Total Inventory Value\n"
            "Inventory Aging\n"
            "Stockout Incidents\n\n"
            "### Analytics\n"
            "**Charts:**\n\n"
            "Line chart: Total Inventory Value Trend\n"
            "Line chart: Inventory Aging Trend\n"
            "Line chart: Stockout Incidents Trend\n"
        )
        req = "Manufacturing Inventory Management app with Dashboard and Analytics"
        out = apply_uploaded_source(defn, upload, requirement=req, prd=prd)
        dash = next(p for p in out["pages"] if p.get("id") == "dashboard")
        kpi = next(b for b in dash["blocks"] if b.get("type") == "kpiRow")
        labels = [str(i.get("label") or "") for i in kpi.get("items") or []]
        self.assertEqual(
            labels,
            ["Total Inventory Value", "Inventory Aging", "Stockout Incidents"],
        )
        self.assertFalse(
            any("ticket" in str(b.get("title") or "").lower() for b in dash.get("blocks") or [])
        )
        analytics = next(p for p in out["pages"] if p.get("id") == "analytics")
        charts = [
            b
            for b in analytics.get("blocks") or []
            if isinstance(b, dict) and b.get("type") in ("lineChart", "barChart", "pieChart")
        ]
        self.assertEqual(len(charts), 3)
        self.assertEqual([b.get("type") for b in charts], ["lineChart", "lineChart", "lineChart"])
        titles = [str(b.get("title") or "") for b in charts]
        self.assertTrue(all("Trend" in t for t in titles))
        self.assertTrue(any("Inventory Value" in t for t in titles))
        self.assertFalse(any("ticket" in t.lower() for t in titles))

    def test_workspace_inventory_value_template_maps_kpis_and_trends(self):
        """Plant/Month/Inventory Value/Aging/Stockout sheets must not become ticket apps."""
        from app_builder.services.operational_metrics_compute import apply_source_data_pipeline
        from app_builder.services.prompt_source_upload import apply_uploaded_source

        columns = [
            "Plant",
            "Month",
            "Inventory Value Inr",
            "Inventory Aging Days",
            "Stockout Incidents",
        ]
        rows = [
            {
                "Plant": "Hyderabad",
                "Month": "Jan",
                "Inventory Value Inr": 4500000,
                "Inventory Aging Days": 25,
                "Stockout Incidents": 4,
            },
            {
                "Plant": "Chennai",
                "Month": "Jan",
                "Inventory Value Inr": 3800000,
                "Inventory Aging Days": 35,
                "Stockout Incidents": 6,
            },
            {
                "Plant": "Hyderabad",
                "Month": "Feb",
                "Inventory Value Inr": 4700000,
                "Inventory Aging Days": 28,
                "Stockout Incidents": 3,
            },
        ]
        upload = {"filename": "Workspace_data_template.xlsx", "columns": columns, "rows": rows}
        prd = (
            "### Dashboard\n**KPIs:**\n\n"
            "Total Inventory Value\nInventory Aging\nStockout Incidents\n\n"
            "### Analytics\n**Charts:**\n\n"
            "Line chart: Total Inventory Value Trend\n"
            "Line chart: Inventory Aging Trend\n"
            "Line chart: Stockout Incidents Trend\n"
        )
        req = "Manufacturing Inventory Management. Screens: 1. Dashboard 2. Analytics 3. Predict 4. Observability"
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
        out = apply_uploaded_source(defn, upload, requirement=req, prd=prd)
        out = apply_source_data_pipeline(
            out, requirement=req, prd=prd, seed_if_empty=False, recompute_from_source=True
        )
        profile = (out.get("meta") or {}).get("dataProfile") or {}
        self.assertEqual(profile.get("domain"), "inventory")
        self.assertNotEqual(profile.get("blueprint"), "support_tickets")
        dash = next(p for p in out["pages"] if p.get("id") == "dashboard")
        kpi = next(b for b in dash["blocks"] if b.get("type") == "kpiRow")
        labels = [str(i.get("label") or "") for i in kpi.get("items") or []]
        self.assertEqual(labels, ["Total Inventory Value", "Inventory Aging", "Stockout Incidents"])
        bag = (out.get("data") or {}).get("kpis_dashboard") or {}
        self.assertNotIn("total_tickets", bag)
        self.assertTrue(str(bag.get("total_inventory_value") or "").startswith("₹"))
        self.assertNotIn(str(bag.get("inventory_aging") or ""), {"", "—"})
        self.assertEqual(str(bag.get("stockout_incidents")), "13")
        analytics = next(p for p in out["pages"] if p.get("id") == "analytics")
        charts = [
            b
            for b in analytics.get("blocks") or []
            if isinstance(b, dict) and b.get("type") == "lineChart"
        ]
        self.assertEqual(len(charts), 3)
        for chart in charts:
            series = [str(s.get("dataKey") or "") for s in chart.get("series") or []]
            self.assertTrue(series)
            self.assertTrue(
                any(
                    key in {"inventory_value_inr", "inventory_aging_days", "stockout_incidents"}
                    for key in series
                ),
                msg=series,
            )
            points = (out.get("data") or {}).get(str(chart.get("dataKey") or "")) or []
            self.assertGreaterEqual(len(points), 2)


if __name__ == "__main__":
    unittest.main()