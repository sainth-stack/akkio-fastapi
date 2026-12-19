import unittest


class TestPrdPromptBuilder(unittest.TestCase):
    def test_manufacturing_prompt_pages_and_product(self):
        from app_builder.services.prd_prompt_builder import (
            build_prd_prompts,
            infer_pages_from_requirement,
            is_multi_page_dashboard_prompt,
        )

        req = """
Create a Manufacturing Quality Monitoring Dashboard with 4 pages:

1. **Dashboard:** Quality KPIs like Total Inspected, First Pass Yield, Defect Rate
2. **Sessions:** Inspection sessions table
3. **Reports:** Export quality reports
4. **Analytics:** Trends and pareto analysis
"""
        self.assertTrue(is_multi_page_dashboard_prompt(req))
        pages = infer_pages_from_requirement(req)
        self.assertEqual(pages, ["Dashboard", "Sessions", "Reports", "Analytics"])

        system, user = build_prd_prompts(req)
        self.assertIn("Application Pages", system)
        self.assertIn("### Dashboard", system)
        self.assertIn("Manufacturing", user)
        self.assertNotIn("1. Product Overview", system)
        self.assertIn("First Pass Yield", req)

    def test_ecommerce_shop_prd_stays_off_dashboard_agents(self):
        from app_builder.services.prd_prompt_builder import (
            build_prd_prompts,
            is_multi_page_dashboard_prompt,
        )

        req = (
            "Build a ecommerce easy shop order management with user features login "
            "features admin features , product , cart ,"
        )
        self.assertFalse(is_multi_page_dashboard_prompt(req))
        system, user = build_prd_prompts(req)
        self.assertNotIn("## AI Agents", system)
        self.assertNotIn("multi-page SaaS", system)
        self.assertIn("Product Detail", system)
        self.assertIn("Do NOT add KPI cards", system)
        self.assertIn("Do not add KPIs, charts", user)
        self.assertNotIn("KPI cards, charts, tables, filters", user)

    def test_named_agents_are_not_replaced_by_inventory_kpi_template(self):
        from app_builder.services.prd_prompt_builder import build_prd_prompts

        req = (
            "Manufacturing inventory.\n"
            "Screens:\n1. Dashboard\n2. Analytics\n3. Predict\n4. Observability\n"
            "Dashboard KPIs:\n- Total Inventory Value\n- Low Stock Items\n- High Risk Materials\n"
            "AI Agents:\n"
            "1. Inventory Agent detects insufficient available stock.\n"
            "2. Supplier Agent discovers that an open purchase order may arrive late.\n"
            "3. Risk Agent classifies the material as high risk and identifies the affected production orders.\n"
        )
        system, user = build_prd_prompts(req)
        self.assertIn("Do NOT create one agent per Dashboard KPI", system)
        self.assertIn("Inventory Agent", system)
        self.assertIn("Supplier Agent", system)
        self.assertIn("Risk Agent", system)
        self.assertNotIn("Overstock Value", system)
        self.assertNotIn("Inventory Turnover", system)
        self.assertIn("Total Inventory Value", system)
        self.assertIn("Do not turn Dashboard KPIs into agents", user)


if __name__ == "__main__":
    unittest.main()
