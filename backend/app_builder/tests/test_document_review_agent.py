"""Review apps read an uploaded document and return only feedback that can be traced to it."""
from __future__ import annotations

import asyncio
import io
import json
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app_builder.services.document_review_agent import (
    ReviewInputError,
    ReviewModelError,
    answer_document_question,
    extract_document_text,
    review_document,
)
from app_builder.services.dynamic_template_agent import apply_dynamic_template, fallback_template, is_review_request

PROMPT = """You are an expert resume reviewer and career coach.

Your task:
Analyze the resume and provide practical, honest, and helpful feedback.

Important rules:
- Do not invent experience, skills, companies, degrees, or achievements.
- Only use information present in the resume.
- If something is missing, say it is missing.
- This is career coaching feedb"""

RESUME = """Priya Nair
priya.nair@example.com | +91 98765 43210
Experience
Support Engineer, Northwind Systems, 2021 to 2024
Responsible for handling customer tickets and
writing help articles
Reduced reply time by 30% using Python scripts
Skills: Python, SQL, Zendesk
"""

REVIEW = {
    "isExpectedDocument": True,
    "summary": "A support engineer resume with one measured result.",
    "sections": [{"name": "Experience", "rating": "needs work", "feedback": "Duties outnumber results."}],
    "strengths": [
        {"point": "Measured result", "evidence": "Reduced reply time by 30% using Python scripts"},
        {"point": "Invented", "evidence": "Led a team of twelve engineers"},
    ],
    "improvements": [
        {"priority": "low", "issue": "No summary", "suggestion": "Add one.", "evidence": ""},
        {"priority": "high", "issue": "Passive wording", "suggestion": "Use verbs.", "evidence": "text that is not there"},
    ],
    "rewrites": [
        {"original": "Responsible for handling customer tickets and writing help articles",
         "improved": "Resolved customer tickets and wrote help articles [add number per week]", "reason": "Active"},
        {"original": "Reduced reply time by 30% using Python scripts",
         "improved": "Reduced reply time by 45% using Python scripts", "reason": "New number"},
        {"original": "Skills: Python, SQL, Zendesk", "improved": "Skills: Python, SQL, Zendesk, Kubernetes", "reason": "New skill"},
        {"original": "writing help articles", "improved": "Wrote help articles, ensuring high satisfaction", "reason": "New claim"},
    ],
    "missing": ["Education"],
    "keywords": ["Python", "Kubernetes", "Java", "Teamwork"],
    "nextSteps": ["Add education"],
}


class _Llm:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        return type("R", (), {"content": self.replies.pop(0)})()


def _app():
    return apply_dynamic_template({"meta": {}}, fallback_template(PROMPT), PROMPT)


class TestDocumentReview(unittest.TestCase):
    def test_resume_prompt_builds_a_review_app(self):
        app = _app()
        model = app["meta"]["reviewModel"]
        self.assertEqual([p["id"] for p in app["pages"]], ["review", "saved_reviews", "rules"])
        self.assertEqual(model["documentLabel"], "resume")
        self.assertIn("Only use information present in the resume.", model["rules"])
        self.assertNotIn("Important rules:", model["rules"])
        self.assertEqual(model["rules"][-1], "This is career coaching feedback, not a hiring decision.")
        self.assertNotIn("recordModel", app["meta"])

    def test_only_document_apps_are_review_apps(self):
        self.assertTrue(is_review_request("Build a contract review app"))
        for prompt in ("Build a timesheet application", "Expense claims with manager review", "Track vendor contracts"):
            self.assertFalse(is_review_request(prompt), prompt)

    def test_unsupported_claims_are_removed(self):
        llm = _Llm(json.dumps(REVIEW))
        out = asyncio.run(review_document(
            _app(), RESUME, job_description="We need Python, Java and Kubernetes.", llm=llm,
        ))
        self.assertEqual([s["point"] for s in out["strengths"]], ["Measured result"])
        # The kept rewrite spans a line break in the document and only adds a placeholder.
        self.assertEqual([r["reason"] for r in out["rewrites"]], ["Active"])
        self.assertEqual(out["removedUnverified"], 4)
        self.assertEqual(out["improvements"][0]["priority"], "high")
        self.assertEqual(out["improvements"][0]["evidence"], "")
        self.assertEqual(out["sections"][0]["rating"], "needs_work")
        # "Teamwork" is not in the job description. "Java" must not match inside another word.
        self.assertEqual(out["jobMatch"], {"found": ["Python"], "notFound": ["Kubernetes", "Java"]})
        self.assertIn("Do not invent experience", llm.calls[0][0].content)

    def test_bad_model_output_is_retried_then_reported(self):
        out = asyncio.run(review_document(_app(), RESUME, llm=_Llm("sorry", json.dumps(REVIEW))))
        self.assertIsNone(out["jobMatch"])
        with self.assertRaises(ReviewModelError):
            asyncio.run(review_document(_app(), RESUME, llm=_Llm("sorry", "sorry")))

    def test_question_uses_the_document(self):
        llm = _Llm("It is missing.")
        answer = asyncio.run(answer_document_question(_app(), RESUME, "Which degree?", [], llm=llm))
        self.assertEqual(answer, "It is missing.")
        self.assertIn("Northwind Systems", llm.calls[0][0].content)

    def test_answer_with_an_unsupported_claim_is_rewritten(self):
        llm = _Llm('Try: "Support engineer with a proven track record."', 'Try: "Support engineer, 2021 to 2024."')
        answer = asyncio.run(answer_document_question(_app(), RESUME, "Write a summary", [], llm=llm))
        self.assertNotIn("proven", answer)
        self.assertEqual(len(llm.calls), 2)

    def test_files_are_read_or_explained(self):
        from docx import Document
        from pypdf import PdfWriter

        from app_builder.services.text_pdf import build_text_pdf

        self.assertIn("Northwind", extract_document_text("cv.PDF", build_text_pdf("Resume", RESUME)))

        doc = Document()
        doc.add_paragraph("Priya Nair")
        table = doc.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "2021 to 2024"
        table.cell(0, 1).text = "Northwind Systems"
        buf = io.BytesIO()
        doc.save(buf)
        self.assertEqual(extract_document_text("cv.docx", buf.getvalue()), "Priya Nair\n2021 to 2024\nNorthwind Systems")

        writer = PdfWriter()
        writer.add_blank_page(200, 200)
        scan = io.BytesIO()
        writer.write(scan)
        for name, raw, message in (
            ("scan.pdf", scan.getvalue(), "no readable text"),
            ("broken.pdf", b"not a pdf", "could not be opened"),
            ("old.doc", b"x", ".docx"),
            ("photo.png", b"x", "PDF, Word"),
            ("empty.txt", b"", "empty"),
        ):
            with self.assertRaises(ReviewInputError) as caught:
                extract_document_text(name, raw)
            self.assertIn(message, str(caught.exception))

    def test_build_skips_generated_dataset_and_policy(self):
        from app_builder.services.json_app_generator import run_json_app_codegen

        events = []

        async def on_event(payload):
            events.append(payload)

        with patch("app_builder.services.json_app_codegen_pipeline._tick", new=AsyncMock()):
            files = asyncio.run(run_json_app_codegen(
                requirement=PROMPT,
                plan_json={"blueprint": {"selected_domain": "others", "domain": "others"}},
                project_name="others-resume",
                on_event=on_event,
                use_llm=False,
            ))
        self.assertFalse({"dataset_agent", "rag_document_agent"} & {e.get("agent") for e in events})
        meta = json.loads(files["frontend/src/mock/data.json"])["meta"]
        self.assertEqual(meta["reviewModel"]["documentLabel"], "resume")
        self.assertIn("frontend/src/renderer/ReviewWorkspace.tsx", files)


class TestDocumentReviewApi(unittest.TestCase):
    def setUp(self):
        from api.app_creator import dynamic_app_router

        self.module = "api.app_creator.dynamic_app_router.load_project_app_definition"
        app = FastAPI()
        app.include_router(dynamic_app_router.router)
        self.client = TestClient(app)
        self.on_disk = patch("app_builder.services.app_data_rag.load_project_app_definition", return_value=_app())
        self.on_disk.start()
        self.addCleanup(self.on_disk.stop)

    def _post(self, app, **kwargs):
        with patch(self.module, return_value=app):
            return self.client.post("/api/apps/demo/document-review", **kwargs)

    def test_upload_returns_a_review(self):
        with patch("app_builder.services.document_review_agent._get_llm", return_value=_Llm(json.dumps(REVIEW))):
            res = self._post(_app(), files={"file": ("cv.txt", RESUME.encode())}, data={"target_role": "Lead"})
        self.assertEqual(res.status_code, 200, res.text)
        self.assertIn("Northwind", res.json()["documentText"])

    def test_errors_are_clear(self):
        self.assertEqual(self._post(_app(), data={"text": "too short"}).status_code, 400)
        self.assertEqual(self._post({"meta": {}}, data={"text": RESUME}).status_code, 404)
        with patch("app_builder.services.document_review_agent._get_llm", side_effect=ValueError("secret detail")):
            res = self._post(_app(), data={"text": RESUME})
        self.assertEqual(res.status_code, 503)
        self.assertNotIn("secret", res.text)


if __name__ == "__main__":
    unittest.main()
