import asyncio
import unittest


class TestPromptRagUpload(unittest.TestCase):
    def test_chunk_and_apply_to_definition(self):
        from app_builder.services.prompt_rag_upload import (
            apply_rag_upload_to_definition,
            chunk_text,
            uploaded_rag_chunks,
        )

        long = "Section A.\n\n" + ("word " * 600)

        upload = {
            "filename": "sop.md",
            "text": "Vendor approval requires 3 quotes.",
            "chunks": ["Vendor approval requires 3 quotes."],
        }
        defn = {"meta": {"appName": "Ops"}, "pages": [], "navigation": [], "data": {}}
        out = apply_rag_upload_to_definition(defn, upload)
        self.assertGreater(len(chunk_text(long, max_chars=400)), 1)
        self.assertEqual(out["meta"]["ragSource"], "upload")
        self.assertEqual(len(out["meta"]["ragDocuments"]), 1)
        rag_chunks = uploaded_rag_chunks(out)
        self.assertTrue(any("Vendor approval" in t for _, t in rag_chunks))

    def test_build_rag_context_prefers_upload_for_policy_query(self):
        from app_builder.services.app_data_rag import build_rag_context
        from app_builder.services.prompt_rag_upload import apply_rag_upload_to_definition

        defn = {
            "meta": {"appName": "Plant", "domain": "manufacturing"},
            "pages": [{"id": "dashboard", "title": "Dashboard", "blocks": []}],
            "data": {"kpis_dashboard": {"spend": "100"}},
        }
        defn = apply_rag_upload_to_definition(
            defn,
            {
                "filename": "policy.txt",
                "text": "Inspection policy: hold lots that fail visual check.",
                "chunks": ["Inspection policy: hold lots that fail visual check."],
            },
        )
        ctx = build_rag_context(defn, "What is the inspection policy?")
        self.assertIn("Inspection policy", ctx)
        self.assertIn("Uploaded knowledge", ctx)

    def test_policy_export_skips_llm_when_upload_present(self):
        from app_builder.services.app_data_rag import build_policy_rag_export
        from app_builder.services.prompt_rag_upload import apply_rag_upload_to_definition

        defn = apply_rag_upload_to_definition(
            {
                "meta": {"appName": "Plant", "domain": "manufacturing"},
                "pages": [],
                "data": {},
            },
            {
                "filename": "manual.pdf",
                "text": "Safety stock must be maintained at 14 days of cover.",
                "chunks": ["Safety stock must be maintained at 14 days of cover."],
            },
        )

        class _Llm:
            async def ainvoke(self, _messages):
                raise AssertionError("LLM should not run when user uploaded RAG")

        text = asyncio.run(build_policy_rag_export(defn, llm=_Llm()))
        self.assertIn("Safety stock", text)
        self.assertIn("RAG knowledge export", text)
        self.assertIn("manual.pdf", text)


if __name__ == "__main__":
    unittest.main()