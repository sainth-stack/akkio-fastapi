import os
import unittest


class TestExcelUpload(unittest.TestCase):
    def _tickets_path(self):
        root = os.path.normpath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..")
        )
        path = os.path.join(root, "tickets.xlsx")
        self.assertTrue(os.path.isfile(path), path)
        return path

    def test_parse_tabular_bytes_xlsx(self):
        from app_builder.services.prompt_source_upload import parse_tabular_bytes

        with open(self._tickets_path(), "rb") as fh:
            raw = fh.read()
        parsed = parse_tabular_bytes("tickets.xlsx", raw)
        self.assertEqual(len(parsed["rows"]), 60)
        self.assertIn("ticket_id", parsed["columns"])
        self.assertEqual(parsed["rows"][0].get("ticket_id"), "VLS-1001")
        created = parsed["rows"][0].get("created_at")
        self.assertIsInstance(created, str)
        self.assertRegex(str(created), r"2026-\d{2}-\d{2}")

    def test_excel_build_pipeline_matches_csv_path(self):
        from app_builder.services.operational_metrics_compute import apply_source_data_pipeline
        from app_builder.services.prompt_source_upload import apply_uploaded_source, parse_tabular_bytes

        with open(self._tickets_path(), "rb") as fh:
            parsed = parse_tabular_bytes("tickets.xlsx", fh.read())
        defn = {
            "meta": {"appName": "Desk", "domain": "others"},
            "pages": [],
            "navigation": [],
            "data": {},
        }
        out = apply_uploaded_source(defn, parsed, requirement="helpdesk from excel")
        piped = apply_source_data_pipeline(
            out, requirement="helpdesk", seed_if_empty=False, recompute_from_source=True
        )
        profile = piped["meta"].get("dataProfile") or {}
        self.assertEqual(profile.get("dateField"), "created_at")
        trend = (piped.get("data") or {}).get("chart_analytics_volume_trend") or []
        self.assertEqual(sum(p.get("ticket_count", 0) for p in trend), 60.0)

    def test_runtime_excel_reupload(self):
        from app_builder.services.data_import_service import merge_upload_bytes
        from app_builder.services.prompt_source_upload import SOURCE_KEY, parse_tabular_bytes, apply_uploaded_source

        with open(self._tickets_path(), "rb") as fh:
            parsed = parse_tabular_bytes("tickets.xlsx", fh.read())
        defn = apply_uploaded_source(
            {"meta": {"appName": "Desk"}, "pages": [], "navigation": [], "data": {}},
            parsed,
            requirement="helpdesk",
        )
        with open(self._tickets_path(), "rb") as fh:
            updated, summary = merge_upload_bytes(defn, filename="reupload.xlsx", raw=fh.read())
        self.assertIn(SOURCE_KEY, summary["updatedKeys"])
        self.assertEqual(summary["rowCount"], 60)
        kpis = (updated.get("data") or {}).get("kpis_dashboard") or {}
        self.assertEqual(str(kpis.get("total_tickets")), "60")


if __name__ == "__main__":
    unittest.main()