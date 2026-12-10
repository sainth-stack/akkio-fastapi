import unittest


class TestAppDataQueryAgent(unittest.TestCase):
    def _defn(self, rows, profile=None):
        meta = {"appName": "Ops", "dataSource": "upload"}
        if profile:
            meta["dataProfile"] = profile
        return {
            "meta": meta,
            "pages": [],
            "data": {"source_uploaded_template": rows},
        }

    def test_manufacturing_inventory_totals_and_breakdown(self):
        from app_builder.services.app_data_query_agent import try_compute_answer

        rows = [
            {"sku": "SKU-1", "product_name": "Bearing A", "warehouse": "WH-East", "quantity_on_hand": 100, "status": "OK"},
            {"sku": "SKU-2", "product_name": "Seal Kit", "warehouse": "WH-West", "quantity_on_hand": 40, "status": "LOW"},
            {"sku": "SKU-3", "product_name": "Motor Mount", "warehouse": "WH-East", "quantity_on_hand": 20, "status": "CRITICAL"},
        ]
        profile = {
            "blueprint": "generic",
            "domain": "inventory",
            "measures": ["quantity_on_hand"],
            "categories": ["warehouse", "status"],
            "primaryMeasure": "quantity_on_hand",
            "primaryLabel": "product_name",
            "primaryCategory": "warehouse",
            "columns": [
                {"field": "sku", "role": "identifier"},
                {"field": "product_name", "role": "label"},
                {"field": "warehouse", "role": "category"},
                {"field": "quantity_on_hand", "role": "measure"},
                {"field": "status", "role": "category"},
            ],
        }
        defn = self._defn(rows, profile)

        total = try_compute_answer(defn, "What is the total quantity on hand?")
        self.assertIsNotNone(total)
        self.assertIn("160", total.replace(",", ""))

        by_wh = try_compute_answer(defn, "quantity on hand by warehouse")
        self.assertIsNotNone(by_wh)
        self.assertIn("WH-East", by_wh)
        self.assertIn("WH-West", by_wh)

        low = try_compute_answer(defn, "How many rows with status LOW?")
        self.assertIsNotNone(low)
        self.assertIn("**1**", low)

        skus = try_compute_answer(defn, "How many SKUs are there?")
        self.assertIsNotNone(skus)
        self.assertIn("3", skus)

        lookup = try_compute_answer(defn, "Show details for SKU-2")
        self.assertIsNotNone(lookup)
        self.assertIn("Seal Kit", lookup)

    def test_vendor_spend_still_works(self):
        from app_builder.services.app_data_query_agent import try_compute_answer

        rows = [
            {"vendor_name": "Apex", "annual_spend_inr_lakh": 120, "risk_level": "High"},
            {"vendor_name": "Nova", "annual_spend_inr_lakh": 80, "risk_level": "Low"},
        ]
        defn = self._defn(
            rows,
            {
                "domain": "vendor",
                "measures": ["annual_spend_inr_lakh"],
                "primaryMeasure": "annual_spend_inr_lakh",
                "primaryLabel": "vendor_name",
                "categories": ["risk_level"],
            },
        )
        ans = try_compute_answer(defn, "total spend")
        self.assertIsNotNone(ans)
        self.assertIn("200", ans.replace(",", "").replace("₹", ""))

        top = try_compute_answer(defn, "top vendors by spend")
        self.assertIsNotNone(top)
        self.assertIn("Apex", top)


if __name__ == "__main__":
    unittest.main()