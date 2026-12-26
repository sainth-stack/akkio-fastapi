"""Missing dataset and RAG document are created only when the user did not upload them."""
from __future__ import annotations

import asyncio
import json
import unittest

from app_builder.services.missing_build_docs import create_missing_build_docs, fallback_dataset


class _Llm:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        return type("R", (), {"content": self.replies.pop(0)})()


class TestMissingBuildDocs(unittest.TestCase):
    def test_uploaded_documents_are_left_alone(self):
        plan = {
            "source_upload": {"filename": "a.csv", "columns": ["id"], "rows": [{"id": "1"}]},
            "rag_upload": {"filename": "p.txt", "text": "Uploaded policy"},
        }
        events = []

        async def emit(payload):
            events.append(payload)

        out = asyncio.run(create_missing_build_docs(
            plan, requirement="Inventory app", emit=emit, use_llm=False,
        ))
        self.assertEqual(out["source_upload"]["filename"], "a.csv")
        self.assertEqual(out["rag_upload"]["text"], "Uploaded policy")
        self.assertEqual(events, [])

    def test_missing_documents_are_created(self):
        dataset = {
            "columns": ["sku", "warehouse", "stock_qty", "status"],
            "rows": [
                {"sku": "A", "warehouse": "WH-1", "stock_qty": 4, "status": "Low"},
                {"sku": "B", "warehouse": "WH-1", "stock_qty": 9, "status": "Ok"},
                {"sku": "C", "warehouse": "WH-2", "stock_qty": 2, "status": "Low"},
                {"sku": "D", "warehouse": "WH-2", "stock_qty": 8, "status": "Ok"},
            ],
        }
        class _SplitLlm:
            async def ainvoke(self, messages):
                text = " ".join(str(getattr(m, "content", "")) for m in messages)
                if "sample dataset" in text:
                    return type("R", (), {"content": json.dumps(dataset)})()
                return type("R", (), {"content": "Inventory Policy\n\nReorder below the level."})()

        llm = _SplitLlm()
        events = []

        async def emit(payload):
            events.append(payload["event"])

        out = asyncio.run(create_missing_build_docs(
            {},
            requirement="Manufacturing inventory",
            domain="manufacturing",
            emit=emit,
            llm=llm,
        ))
        self.assertTrue(out["source_upload"]["generated"])
        self.assertEqual(len(out["source_upload"]["rows"]), 4)
        self.assertTrue(out["rag_upload"]["generated"])
        self.assertIn("Reorder", out["rag_upload"]["text"])
        self.assertIn("agent_start", events)
        self.assertIn("required_docs_ready", events)

    def test_fallback_dataset_has_rows(self):
        data = fallback_dataset("Inventory management with warehouses")
        self.assertGreaterEqual(len(data["rows"]), 4)
        self.assertTrue(data["generated"])


if __name__ == "__main__":
    unittest.main()
