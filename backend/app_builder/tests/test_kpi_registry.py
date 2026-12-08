import unittest


class TestKpiRegistry(unittest.TestCase):
    def test_extract_formal_kpis_from_prd_section(self):
        from app_builder.services.kpi_registry import extract_formal_kpi_labels

        prd = """
### Dashboard
**Purpose:** Overview
**KPIs:**
- Total Tickets Logged
- Open Tickets
- Critical Open
**Charts:**
- Donut chart: by status
"""
        labels = extract_formal_kpi_labels(prd=prd, requirement="")
        self.assertEqual(labels[:3], ["Total Tickets Logged", "Open Tickets", "Critical Open"])

    def test_merge_ticket_labels_keeps_stable_keys(self):
        from app_builder.services.kpi_registry import (
            dashboard_kpi_items_from_prompt,
            merge_prompt_labels_onto_canonical,
        )
        from app_builder.services.ticket_analytics import support_kpi_items

        prd = """
### Dashboard
**KPIs:**
- Total Tickets Logged
- Open Tickets
- Resolved and Closed
- Critical Open Cases
- Resolution rate %
"""
        prompt = dashboard_kpi_items_from_prompt(prd=prd, requirement="")
        merged = merge_prompt_labels_onto_canonical(support_kpi_items(), prompt)
        keys = [i["valueKey"] for i in merged]
        self.assertEqual(keys[:5], list(support_kpi_items()[i]["valueKey"] for i in range(5)))
        labels = " ".join(i["label"] for i in merged).lower()
        self.assertIn("open", labels)
        self.assertIn("critical", labels)

    def test_upload_layout_uses_prd_kpi_names_for_tickets(self):
        from app_builder.services.prompt_source_upload import apply_uploaded_source

        prd = """
### Dashboard
**KPIs:**
- Total Tickets Logged
- Open Tickets
- Critical Open
- Resolution rate
"""
        req = "IT helpdesk from upload with RAG"
        columns = ["ticket_id", "status", "priority"]
        rows = [
            {"ticket_id": "VLS-1", "status": "open", "priority": "high"},
            {"ticket_id": "VLS-2", "status": "closed", "priority": "low"},
        ]
        upload = {"filename": "t.csv", "columns": columns, "rows": rows}
        defn = {
            "meta": {"appName": "Desk", "domain": "support", "generatedBy": "llm"},
            "pages": [{"id": "dashboard", "title": "Dashboard", "blocks": []}],
            "navigation": [{"label": "Dashboard", "path": "/", "icon": "Dashboard", "pageId": "dashboard"}],
            "data": {},
        }
        out = apply_uploaded_source(defn, upload, requirement=req, prd=prd)
        dash = next(p for p in out["pages"] if p.get("id") == "dashboard")
        kpi = next(b for b in dash["blocks"] if b.get("type") == "kpiRow")
        labels = [i["label"] for i in kpi["items"]]
        self.assertTrue(any("Total Tickets" in lb for lb in labels))
        self.assertTrue(any("Open" in lb for lb in labels))
        keys = {i["valueKey"] for i in kpi["items"]}
        self.assertIn("total_tickets", keys)
        self.assertIn("tickets_open", keys)


if __name__ == "__main__":
    unittest.main()