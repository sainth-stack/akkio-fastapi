"""Others workflow apps get login, roles, and synthetic users from the prompt."""
from __future__ import annotations

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

from app_builder.services.app_auth_model import build_auth_model, wants_app_auth
from app_builder.services.dynamic_template_agent import apply_dynamic_template, fallback_template


class TestAppAuthModel(unittest.TestCase):
    def test_timesheet_gets_employee_and_admin(self):
        template = fallback_template("Build a timesheet application")
        self.assertTrue(wants_app_auth("Build a timesheet application", template))
        auth = build_auth_model("Build a timesheet application", template)
        self.assertIsNotNone(auth)
        assert auth is not None
        self.assertEqual([role["id"] for role in auth["roles"]], ["employee", "admin"])
        employee = next(role for role in auth["roles"] if role["id"] == "employee")
        admin = next(role for role in auth["roles"] if role["id"] == "admin")
        self.assertTrue(employee["ownRecordsOnly"])
        self.assertFalse(employee["canApprove"])
        self.assertIn("timesheets", employee["pages"])
        self.assertNotIn("approvals", employee["pages"])
        self.assertEqual(admin["pages"], ["*"])
        self.assertTrue(admin["canApprove"])
        self.assertEqual(auth["ownerField"], "employee")
        usernames = {user["username"] for user in auth["users"]}
        self.assertIn("admin", usernames)
        self.assertTrue(any(user["role"] == "employee" for user in auth["users"]))

    def test_prompt_credentials_are_kept(self):
        template = fallback_template("timesheet")
        auth = build_auth_model(
            "Timesheet with employee and admin login. "
            "Credentials: ravi/ravi99 (employee), boss/boss99 (admin).",
            template,
        )
        assert auth is not None
        by_name = {user["username"]: user for user in auth["users"]}
        self.assertEqual(by_name["ravi"]["password"], "ravi99")
        self.assertEqual(by_name["ravi"]["role"], "employee")
        self.assertEqual(by_name["boss"]["password"], "boss99")
        self.assertEqual(by_name["boss"]["role"], "admin")
        self.assertNotIn("users", by_name)

    def test_short_login_maps_to_sample_employee_name(self):
        template = fallback_template("timesheet")
        auth = build_auth_model(
            "Timesheet login. Credentials: asha/asha123 (employee), admin/admin123 (admin).",
            template,
        )
        assert auth is not None
        asha = next(user for user in auth["users"] if user["username"] == "asha")
        self.assertEqual(asha["name"], "Asha Rao")

    def test_resume_has_no_login(self):
        template = fallback_template("Resume reviewer. Do not invent experience.")
        self.assertFalse(wants_app_auth("Resume reviewer", template))
        self.assertIsNone(build_auth_model("Resume reviewer", template))

    def test_apply_template_attaches_auth_model(self):
        template = fallback_template("timesheet")
        app = apply_dynamic_template({"meta": {}}, template, "Build a timesheet with login")
        self.assertIn("app_auth", app["meta"]["capabilities"])
        self.assertEqual(app["meta"]["authModel"]["ownerField"], "employee")
        resume = apply_dynamic_template(
            {"meta": {}},
            fallback_template("resume reviewer"),
            "resume reviewer",
        )
        self.assertNotIn("authModel", resume["meta"])
        self.assertNotIn("app_auth", resume["meta"].get("capabilities") or [])

    def test_generated_app_includes_login_pages(self):
        from app_builder.services.json_app_generator import run_json_app_codegen

        with patch("app_builder.services.json_app_codegen_pipeline._tick", new=AsyncMock()):
            files = asyncio.run(run_json_app_codegen(
                requirement="Build a timesheet with employee and admin login",
                plan_json={"blueprint": {"selected_domain": "others", "domain": "others"}},
                project_name="auth-timesheet",
                use_llm=False,
            ))
        meta = json.loads(files["frontend/src/mock/data.json"])["meta"]
        self.assertTrue(meta["authModel"]["enabled"])
        self.assertIn("frontend/src/pages/LoginPage.tsx", files)
        self.assertIn("frontend/src/pages/RegisterPage.tsx", files)
        self.assertIn("frontend/src/auth/appAuth.ts", files)
        self.assertIn("Sign in", files["frontend/src/pages/LoginPage.tsx"])
        self.assertIn("canApprove", files["frontend/src/auth/appAuth.ts"])


if __name__ == "__main__":
    unittest.main()
