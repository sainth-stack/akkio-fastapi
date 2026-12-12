import json
import unittest


class TestSourceDataPipeline(unittest.TestCase):
    def _manufacturing_defn(self):
        return {
            "meta": {"appName": "Ops", "domain": "manufacturing", "description": "MTBF maintenance"},
            "pages": [
                {
                    "id": "dashboard",
                    "title": "Dashboard",
                    "blocks": [
                        {
                            "type": "kpiRow",
                            "dataKey": "kpis_dashboard",
                            "items": [
                                {"label": "Total Maintenance Work Orders", "valueKey": "total_work_orders"},
                                {"label": "MTBF", "valueKey": "mtbf"},
                                {"label": "MTTR", "valueKey": "mttr"},
                            ],
                        }
                    ],
                },
                {
                    "id": "analytics",
                    "title": "Analytics",
                    "blocks": [
                        {
                            "type": "dataTable",
                            "dataKey": "table_analytics",
                            "columns": [
                                {"field": "work_order_id", "header": "Work order"},
                                {"field": "downtime_hours", "header": "Downtime (h)"},
                                {"field": "mtbf_hours", "header": "MTBF (h)"},
                                {"field": "mttr_hours", "header": "MTTR (h)"},
                                {"field": "status", "header": "Status"},
                            ],
                        }
                    ],
                },
            ],
            "navigation": [{"pageId": "dashboard", "path": "/", "label": "Dashboard"}],
            "data": {},
        }

    def test_template_has_operational_columns_not_label_value(self):
        from app_builder.services.source_dataset_planner import build_template_sheets
        from app_builder.services.source_data_constants import TEMPLATE_SAMPLE_ROWS
        from app_builder.services.operational_metrics_compute import apply_source_data_pipeline

        defn = apply_source_data_pipeline(
            self._manufacturing_defn(), seed_if_empty=True, recompute_from_source=True
        )
        sheets = build_template_sheets(defn)
        self.assertTrue(sheets)
        first = next(iter(sheets.values()))
        self.assertIn("Work order", first[0].keys())
        self.assertNotIn("label", first[0])
        self.assertLessEqual(len(first), TEMPLATE_SAMPLE_ROWS)

    def test_template_ignores_huge_live_bag(self):
        from app_builder.services.source_dataset_planner import build_template_sheets
        from app_builder.services.source_data_constants import TEMPLATE_SAMPLE_ROWS
        from app_builder.services.operational_metrics_compute import apply_source_data_pipeline

        defn = apply_source_data_pipeline(
            self._manufacturing_defn(), seed_if_empty=True, recompute_from_source=True
        )
        bag = defn.get("data") or {}
        for key in list(bag.keys()):
            if str(key).startswith("source_") and isinstance(bag[key], list):
                bag[key] = bag[key] * 20
                break
        defn["data"] = bag
        sheets = build_template_sheets(defn)
        rows = next(iter(sheets.values()))
        live = next(
            v for k, v in bag.items() if str(k).startswith("source_") and isinstance(v, list)
        )
        self.assertEqual(len(rows), len(live))

    def test_quality_charts_map_source_columns(self):
        from app_builder.services.operational_metrics_compute import apply_source_data_pipeline

        defn = {
            "meta": {"domain": "manufacturing", "description": "Quality FPY defect"},
            "pages": [
                {
                    "id": "dashboard",
                    "blocks": [
                        {
                            "type": "lineChart",
                            "title": "First Pass Yield (FPY) trend over time",
                            "dataKey": "chart_fpy_trend",
                            "xAxisKey": "period",
                            "series": [{"dataKey": "fpy", "name": "First-pass yield"}],
                        },
                        {
                            "type": "barChart",
                            "title": "Quality defects by production line",
                            "dataKey": "chart_defects_line",
                            "xAxisKey": "name",
                            "series": [{"dataKey": "defects", "name": "Defects"}],
                        },
                    ],
                }
            ],
            "data": {},
        }
        out = apply_source_data_pipeline(defn, seed_if_empty=True, recompute_from_source=True)
        bag = out.get("data") or {}
        trend = bag.get("chart_fpy_trend") or []
        self.assertTrue(trend)
        self.assertTrue(any((row.get("fpy") or 0) > 10 for row in trend))
        by_line = bag.get("chart_defects_line") or []
        self.assertTrue(by_line)
        self.assertIn("production_line", by_line[0])

    def test_upload_recomputes_kpis(self):
        from app_builder.services.data_import_service import merge_upload_bytes

        defn = self._manufacturing_defn()
        csv_body = (
            "Work order,Downtime (h),MTBF (h),MTTR (h),Status\n"
            "WO-1,2.0,400,1.5,Closed\n"
            "WO-2,3.0,380,2.0,Open\n"
        ).encode()
        updated, summary = merge_upload_bytes(
            defn,
            filename="maintenance_events.csv",
            raw=csv_body,
        )
        bag = updated.get("data") or {}
        self.assertIn("source_", summary["updatedKeys"][0])
        kpis = bag.get("kpis_dashboard") or {}
        self.assertIn("mtbf", kpis)
        self.assertIn("h", str(kpis.get("mtbf", "")))

    def test_inventory_all_nav_pages_get_widgets(self):
        from app_builder.services.operational_metrics_compute import apply_source_data_pipeline

        defn = {
            "version": 1,
            "meta": {"appName": "Inventory Visibility", "domain": "inventory"},
            "navigation": [
                {"label": "Dashboard", "path": "/", "icon": "Dashboard", "pageId": "dashboard"},
                {"label": "Inventory", "path": "/inventory", "icon": "Inventory", "pageId": "inventory"},
                {"label": "Reports", "path": "/reports", "icon": "Assessment", "pageId": "reports"},
            ],
            "pages": [
                {
                    "id": "dashboard",
                    "title": "Dashboard",
                    "blocks": [{"type": "kpiRow", "dataKey": "kpis_dashboard", "items": [{"label": "SKUs", "valueKey": "skus"}]}],
                },
                {"id": "inventory", "title": "Inventory", "subtitle": "Browse stock", "blocks": []},
                {"id": "reports", "title": "Reports", "subtitle": "Leadership summary", "blocks": []},
            ],
            "data": {},
        }
        out = apply_source_data_pipeline(
            defn,
            requirement="inventory visibility sku warehouse",
            prd="inventory app",
            seed_if_empty=True,
            recompute_from_source=True,
        )
        for pid in ("dashboard", "inventory", "reports"):
            page = next(p for p in out["pages"] if p["id"] == pid)
            types = [
                b["type"]
                for b in page.get("blocks") or []
                if b.get("type") in ("kpiRow", "lineChart", "barChart", "pieChart", "dataTable")
            ]
            self.assertGreaterEqual(len(types), 2, msg=f"{pid} blocks={types}")


    def test_generic_dashboard_blocks_map_from_source(self):
        from app_builder.services.operational_metrics_compute import apply_source_data_pipeline

        defn = {
            "meta": {"appName": "Maintenance Dashboard", "domain": "manufacturing_maintenance", "description": "MTBF MTTR maintenance"},
            "pages": [
                {
                    "id": "dashboard",
                    "title": "Dashboard",
                    "blocks": [
                        {
                            "type": "lineChart",
                            "title": "Dashboard trend",
                            "dataKey": "chart_dashboard_trend",
                            "xAxisKey": "period",
                            "series": [{"dataKey": "value", "name": "Value"}],
                        },
                        {
                            "type": "barChart",
                            "title": "Dashboard breakdown",
                            "dataKey": "chart_dashboard_breakdown",
                            "xAxisKey": "category",
                            "series": [{"dataKey": "value", "name": "Value"}],
                        },
                        {
                            "type": "dataTable",
                            "title": "Dashboard records",
                            "dataKey": "table_dashboard",
                            "columns": [
                                {"field": "id", "header": "ID"},
                                {"field": "name", "header": "Name"},
                                {"field": "status", "header": "Status"},
                            ],
                        },
                    ],
                },
                {
                    "id": "analytics",
                    "title": "Analytics",
                    "blocks": [
                        {
                            "type": "barChart",
                            "title": "Maintenance events by machine",
                            "dataKey": "series_analytics_1_bar",
                            "xAxisKey": "category",
                            "series": [
                                {"dataKey": "actual", "name": "Actual"},
                                {"dataKey": "benchmark", "name": "Benchmark"},
                            ],
                        },
                    ],
                },
            ],
            "navigation": [{"pageId": "dashboard", "path": "/", "label": "Dashboard"}],
            "data": {},
        }
        out = apply_source_data_pipeline(defn, seed_if_empty=True, recompute_from_source=True)
        bag = out.get("data") or {}
        trend = bag.get("chart_dashboard_trend") or []
        self.assertTrue(trend)
        self.assertTrue(any((row.get("value") or 0) > 0 for row in trend))
        breakdown = bag.get("chart_dashboard_breakdown") or []
        self.assertTrue(breakdown)
        self.assertIn("machine", breakdown[0])
        table = bag.get("table_dashboard") or []
        self.assertTrue(table[0].get("id"))
        self.assertTrue(table[0].get("name"))
        bar = bag.get("series_analytics_1_bar") or []
        self.assertTrue(any((row.get("actual") or 0) > 0 for row in bar))

    def test_new_apps_get_distinct_source_rows(self):
        from app_builder.services.operational_metrics_compute import apply_source_data_pipeline

        req = "manufacturing inventory supply chain vendor dashboard"
        a = apply_source_data_pipeline(
            {"meta": {"appName": "Plant A Inventory", "domain": "manufacturing"}, "pages": [], "data": {}},
            requirement=req,
            prd="",
            project_id="plant-a-001",
            seed_if_empty=True,
            recompute_from_source=True,
        )
        b = apply_source_data_pipeline(
            {"meta": {"appName": "Plant B Vendor Hub", "domain": "manufacturing"}, "pages": [], "data": {}},
            requirement=req,
            prd="",
            project_id="plant-b-002",
            seed_if_empty=True,
            recompute_from_source=True,
        )
        key = "source_inventory_items"
        self.assertIn(key, a.get("data") or {})
        self.assertIn(key, b.get("data") or {})
        ra = (a["data"][key] or [])[0]
        rb = (b["data"][key] or [])[0]
        self.assertNotEqual(ra, rb)
        self.assertTrue(a["meta"].get("seedSalt"))
        self.assertNotEqual(a["meta"]["seedSalt"], b["meta"]["seedSalt"])

    def test_llm_prompt_rows_and_kpis_are_kept(self):
        from app_builder.schemas.app_definition import AppDefinition
        from app_builder.services.operational_metrics_compute import apply_source_data_pipeline
        from app_builder.services.production_dataset_enhancer import enhance_production_datasets

        model = AppDefinition.model_validate({
            "meta": {"appName": "Stockroom", "domain": "inventory", "generatedBy": "llm_pipeline"},
            "navigation": [{"label": "Dashboard", "path": "/", "pageId": "dashboard"}],
            "pages": [{
                "id": "dashboard",
                "title": "Dashboard",
                "blocks": [
                    {"type": "kpiRow", "dataKey": "kpis_dashboard", "items": [{"label": "Days of supply", "valueKey": "days_of_supply"}]},
                    {"type": "dataTable", "dataKey": "stock", "columns": [
                        {"field": "sku", "header": "SKU"},
                        {"field": "warehouse", "header": "Warehouse"},
                        {"field": "quantity_on_hand", "header": "On hand"},
                        {"field": "status", "header": "Status"},
                    ]},
                ],
            }],
            "mock": {
                "kpis_dashboard": {"days_of_supply": "18 days"},
                "stock": [
                    {"sku": "BRG-440", "warehouse": "Pune DC", "quantity_on_hand": 240, "status": "Below reorder"},
                    {"sku": "SEL-12", "warehouse": "Chennai DC", "quantity_on_hand": 80, "status": "Healthy"},
                ],
            },
        })
        enhanced = enhance_production_datasets(model)
        self.assertEqual(enhanced.mock["kpis_dashboard"]["days_of_supply"], "18 days")
        self.assertEqual(enhanced.mock["stock"][0]["status"], "Below reorder")
        self.assertEqual(len(enhanced.mock["stock"]), 2)
        piped = apply_source_data_pipeline(
            {**enhanced.model_dump(mode="json"), "data": enhanced.mock},
            requirement="manufacturing inventory dashboard for warehouse stock and reorder points",
            seed_if_empty=True,
            recompute_from_source=True,
        )
        stock = (piped.get("data") or {})["stock"]
        self.assertEqual(stock[0]["sku"], "BRG-440")
        self.assertEqual(stock[0]["warehouse"], "Pune DC")
        self.assertEqual((piped.get("data") or {})["kpis_dashboard"]["days_of_supply"], "18 days")
        self.assertNotIn("WO-", str(stock))
        self.assertNotIn("CNC Mill", str(stock))


class TestPromptSchema(unittest.TestCase):
    def test_inventory_prd_prompt_does_not_ask_for_mttr(self):
        from app_builder.services.prd_prompt_builder import build_prd_prompts

        system, _user = build_prd_prompts(
            "Build a manufacturing inventory dashboard (Dashboard, Analytics, Reports) for warehouse stock and reorder points"
        )
        self.assertNotIn("MTTR", system)
        self.assertNotIn("MTBF", system)

    def test_maintenance_prd_prompt_keeps_mttr(self):
        from app_builder.services.prd_prompt_builder import build_prd_prompts

        system, _user = build_prd_prompts(
            "Build a maintenance dashboard (Dashboard, Analytics) for MTBF and MTTR"
        )
        self.assertIn("MTTR", system)

    def test_predict_fields_follow_the_prompt_not_mttr(self):
        from app_builder.services.predict_config import build_predict_config

        cfg = build_predict_config({
            "meta": {"requirement": "manufacturing inventory warehouse stock"},
            "pages": [{
                "blocks": [
                    {"type": "kpiRow", "items": [
                        {"label": "Days of supply", "valueKey": "days_of_supply"},
                        {"label": "MTTR", "valueKey": "mttr_hours"},
                    ]},
                    {"type": "dataTable", "columns": [
                        {"field": "quantity_on_hand", "header": "Qty on hand", "type": "number"},
                        {"field": "sku", "header": "SKU"},
                    ]},
                ],
            }],
        })
        keys = [field["key"] for field in cfg["fields"]]
        # Non-upload apps may use KPI keys; MTTR must never appear.
        self.assertTrue("days_of_supply" in keys or "quantity_on_hand" in keys)
        self.assertNotIn("mttr_hours", keys)
        self.assertNotIn("sku", keys)

    def test_uploaded_prompt_rows_are_the_table_and_the_download(self):
        from app_builder.services.operational_metrics_compute import apply_source_data_pipeline
        from app_builder.services.prompt_source_upload import apply_uploaded_source, parse_tabular_bytes
        from app_builder.services.source_dataset_planner import build_template_sheets

        parsed = parse_tabular_bytes(
            "orders.csv",
            b"Order,Amount,Region\nPO-1,100,West\nPO-2,250,East\n",
        )
        defn = {
            "meta": {
                "appName": "Sales",
                "domain": "sales",
                "generatedBy": "llm",
                "description": "sales",
            },
            "navigation": [{"label": "Dashboard", "path": "/", "icon": "Dashboard", "pageId": "dashboard"}],
            "pages": [{
                "id": "dashboard",
                "title": "Dashboard",
                "blocks": [
                    {
                        "type": "dataTable",
                        "title": "Orders",
                        "dataKey": "table_orders",
                        "columns": [{"field": "sku", "header": "SKU"}],
                    },
                ],
            }],
            "data": {"table_orders": [{"sku": "SHOULD-NOT-SURVIVE"}]},
        }
        out = apply_uploaded_source(defn, parsed, requirement="sales dashboard")
        rows = out["data"]["source_uploaded_template"]
        self.assertEqual([row["order"] for row in rows], ["PO-1", "PO-2"])
        self.assertEqual(rows[0]["amount"], 100)
        table = next(
            b
            for b in out["pages"][0]["blocks"]
            if isinstance(b, dict) and b.get("type") == "dataTable"
        )
        self.assertEqual(table["dataKey"], "source_uploaded_template")
        self.assertEqual(table["columns"][0]["header"], "Order")

        piped = apply_source_data_pipeline(out, requirement="sales dashboard", seed_if_empty=True)
        self.assertEqual(piped["data"]["source_uploaded_template"][0]["order"], "PO-1")
        sheets = build_template_sheets(piped)
        flat = json.dumps(sheets)
        self.assertIn("PO-1", flat)
        self.assertIn("West", flat)
        self.assertNotIn("SHOULD-NOT-SURVIVE", flat)

    def test_material_management_prompt_uses_inventory_not_inspection(self):
        from app_builder.services.source_dataset_planner import align_llm_tables_to_canonical_source, infer_source_datasets

        req = "build a manufacturing Material management (Dashboard, Analytics, Reports) with RAG and Predict"
        defn = {
            "meta": {"appName": "Materials", "domain": "manufacturing", "generatedBy": "llm"},
            "navigation": [{"label": "Dashboard", "path": "/", "icon": "Dashboard", "pageId": "dashboard"}],
            "pages": [{
                "id": "dashboard",
                "title": "Dashboard",
                "blocks": [{
                    "type": "dataTable",
                    "dataKey": "table_dashboard",
                    "columns": [
                        {"field": "inspection_id", "header": "Inspection ID"},
                        {"field": "units_inspected", "header": "Units inspected"},
                    ],
                }],
            }],
            "data": {
                "source_quality_inspections": [{"inspection_id": "X-1", "units_inspected": 100}],
            },
        }
        ds = infer_source_datasets(defn, requirement=req)
        self.assertEqual(ds[0]["id"], "inventory_items")
        fields = {c["field"] for c in ds[0]["columns"]}
        self.assertIn("sku", fields)
        self.assertNotIn("inspection_id", fields)

        aligned = align_llm_tables_to_canonical_source(defn, requirement=req)
        row = aligned["data"]["source_inventory_items"][0]
        self.assertIn("sku", row)
        dash_table = aligned["pages"][0]["blocks"][0]
        self.assertEqual(dash_table["dataKey"], "source_inventory_items")

    def test_vendor_prompt_table_is_source_of_truth_not_inspection(self):
        from app_builder.services.operational_metrics_compute import apply_source_data_pipeline
        from app_builder.services.source_dataset_planner import infer_source_datasets

        req = """Manufacturing vendor management dashboard with KPIs and charts.
vendor_id\tvendor_name\tcategory\tlocation\tannual_spend_inr_lakh\trisk_level
VEN001\tApex Steel Works\tSteel\tBengaluru\t42\tLow
VEN002\tGlobal Plastics\tPlastics\tHyderabad\t19\tHigh"""
        defn = {
            "meta": {"appName": "Vendors", "domain": "manufacturing", "generatedBy": "llm"},
            "navigation": [{"label": "Dashboard", "path": "/", "icon": "Dashboard", "pageId": "dashboard"}],
            "pages": [{
                "id": "dashboard",
                "title": "Dashboard",
                "blocks": [{
                    "type": "dataTable",
                    "dataKey": "table_dashboard",
                    "columns": [
                        {"field": "inspection_id", "header": "Inspection ID"},
                        {"field": "defect_rate_pct", "header": "Defect rate (%)"},
                    ],
                }],
            }],
            "data": {},
        }
        ds = infer_source_datasets(defn, requirement=req)
        self.assertIn(ds[0]["id"], {"vendor_master", "uploaded_template"})
        self.assertNotIn("inspection_id", {c["field"] for c in ds[0]["columns"]})

        piped = apply_source_data_pipeline(defn, requirement=req, seed_if_empty=True, recompute_from_source=True)
        rows = piped["data"]["source_uploaded_template"]
        self.assertEqual(rows[0]["vendor_id"], "VEN001")
        self.assertEqual(rows[1]["vendor_name"], "Global Plastics")
        self.assertNotIn("inspection_id", rows[0])
        self.assertEqual(str(piped["meta"].get("dataSource")), "prompt")

    def test_vendor_prompt_ignores_prd_inspection_keywords_for_data(self):
        from app_builder.services.operational_metrics_compute import apply_source_data_pipeline
        from app_builder.services.source_dataset_planner import align_llm_tables_to_canonical_source

        req = (
            "build a manufacturing Vendor management (Dashboard, Analytics, Reports)\n"
            "with RAG chat, Predict, and LLM observability"
        )
        prd = (
            "# Quality inspection\n"
            "Track inspection_id, production_line, units_inspected, defect_rate_pct, first_pass_yield_pct\n"
        )
        defn = {
            "meta": {"appName": "Vendors", "domain": "manufacturing", "generatedBy": "llm"},
            "navigation": [{"label": "Dashboard", "path": "/", "icon": "Dashboard", "pageId": "dashboard"}],
            "pages": [{
                "id": "dashboard",
                "title": "Dashboard",
                "blocks": [{
                    "type": "dataTable",
                    "dataKey": "table_dashboard",
                    "columns": [
                        {"field": "inspection_id", "header": "Inspection ID"},
                        {"field": "defect_rate_pct", "header": "Defect rate (%)"},
                    ],
                }],
            }],
            "data": {},
        }
        aligned = align_llm_tables_to_canonical_source(defn, requirement=req, prd=prd, seed_if_missing=True)
        dk = "source_vendor_master"
        self.assertIn(dk, aligned.get("data") or {})
        row = aligned["data"][dk][0]
        self.assertIn("vendor_id", row)
        self.assertNotIn("inspection_id", row)

        piped = apply_source_data_pipeline(defn, requirement=req, prd=prd, seed_if_empty=True)
        rows = piped["data"].get(dk) or piped["data"].get("source_uploaded_template") or []
        self.assertTrue(rows)
        self.assertNotIn("inspection_id", rows[0])


if __name__ == "__main__":
    unittest.main()
