"""Build in-app login, roles, and synthetic users for Others workflow apps.

Generated JSON apps have no per-app database. Users and sessions live in the app
definition and the browser. Approvals and row filters still follow the role model.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

_ROLE_ALIASES = {
    "admin": "admin",
    "administrator": "admin",
    "manager": "admin",
    "supervisor": "admin",
    "approver": "admin",
    "hr": "admin",
    "employee": "employee",
    "staff": "employee",
    "worker": "employee",
    "user": "employee",
    "member": "employee",
    "traveler": "employee",
    "submitter": "employee",
}

_ADMIN_PAGES = frozenset({"approvals", "reports", "users", "admin", "settings"})
_CREATE_PAGES = frozenset({"timesheets", "expenses", "trips", "records", "claims", "entries"})
_SKIP_USERNAMES = frozenset({
    "http", "https", "user", "username", "users", "login", "logins", "credentials",
    "credential", "with", "and", "for", "the", "demo", "account", "accounts",
})


def wants_app_auth(requirement: str, template: Optional[Dict[str, Any]] = None) -> bool:
    """Turn login on for multi-level workflow apps, or when the prompt asks for it."""
    text = (requirement or "").lower()
    kind = str((template or {}).get("kind") or "")
    app = str((template or {}).get("appName") or "")
    if kind == "review" or app == "Resume Review":
        return False
    if re.search(
        r"\b(login|log in|sign[- ]?in|register|sign[- ]?up|authentication|auth|"
        r"credentials?|username|password|roles?|employee\s*(and|&|/)?\s*admin|"
        r"admin\s*(and|&|/)?\s*employee|multi[- ]?level|user\s*levels?)\b",
        text,
    ):
        return True
    # Timesheet / expense / travel naturally have a submitter and an approver.
    if app in {"Timesheets", "Expenses", "Travel"}:
        return True
    pages = {(page.get("id") or "").lower() for page in (template or {}).get("pages") or []}
    return "approvals" in pages


def _slug_user(name: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "", (name or "").lower())
    return (base[:16] or "user")


def _password_for(username: str) -> str:
    return f"{username}123"


def _parse_named_credentials(requirement: str) -> List[Dict[str, str]]:
    """Pull usernames and passwords the user wrote in the prompt."""
    text = requirement or ""
    found: List[Dict[str, str]] = []
    seen = set()

    patterns = [
        # asha/asha123 (employee) — slash or pipe only, so "Credentials: asha/..." stays intact
        re.compile(
            r"(?P<user>[A-Za-z][\w.+-]{1,32})\s*[\/|]\s*(?P<pass>[^\s,;()\/]+)"
            r"(?:\s*[\(,\-:]\s*(?:role\s*[:=]\s*)?(?P<role>admin|administrator|manager|"
            r"supervisor|approver|hr|employee|staff|worker|user|member|traveler))?",
            re.I,
        ),
        # username: asha, password: asha123, role: employee
        re.compile(
            r"user(?:name)?\s*[:=]\s*(?P<user>[A-Za-z][\w.+-]{1,32})"
            r"[^\n]{0,40}?pass(?:word)?\s*[:=]\s*(?P<pass>[^\s,;]+)"
            r"(?:[^\n]{0,40}?role\s*[:=]\s*(?P<role>[A-Za-z_]+))?",
            re.I,
        ),
    ]
    for pattern in patterns:
        for match in pattern.finditer(text):
            username = match.group("user").strip().lower()
            password = match.group("pass").strip()
            if username in _SKIP_USERNAMES:
                continue
            if password.lower() in {"password", "pass", "role"}:
                continue
            if username in seen:
                continue
            seen.add(username)
            raw_role = (match.groupdict().get("role") or "").lower()
            role = _ROLE_ALIASES.get(raw_role) or (
                "admin" if username in {"admin", "manager", "hr", "approver"} else "employee"
            )
            name = username.replace(".", " ").replace("_", " ").title()
            found.append({
                "username": username,
                "password": password,
                "name": name,
                "role": role,
            })
    return found[:12]


def _roles_from_prompt(requirement: str) -> List[str]:
    text = (requirement or "").lower()
    roles: List[str] = []
    if re.search(r"\b(admin|administrator|manager|supervisor|approver|hr)\b", text):
        roles.append("admin")
    if re.search(r"\b(employee|staff|worker|member|traveler|submitter)\b", text):
        roles.append("employee")
    if not roles:
        roles = ["employee", "admin"]
    ordered: List[str] = []
    for role in ("employee", "admin"):
        if role in roles and role not in ordered:
            ordered.append(role)
    for role in roles:
        if role not in ordered:
            ordered.append(role)
    return ordered


def _owner_field(columns: List[str]) -> str:
    for field in ("employee", "traveler", "owner", "name", "user", "submitted_by"):
        if field in columns:
            return field
    return "employee"


def _role_defs(role_ids: List[str], page_ids: List[str]) -> List[Dict[str, Any]]:
    defs: List[Dict[str, Any]] = []
    employee_pages = [pid for pid in page_ids if pid not in _ADMIN_PAGES] or list(page_ids[:2])
    for role_id in role_ids:
        if role_id == "admin":
            defs.append({
                "id": "admin",
                "label": "Admin",
                "pages": ["*"],
                "canCreate": True,
                "canApprove": True,
                "ownRecordsOnly": False,
                "defaultRegisterRole": False,
            })
        else:
            defs.append({
                "id": "employee",
                "label": "Employee",
                "pages": employee_pages or ["dashboard"],
                "canCreate": True,
                "canApprove": False,
                "ownRecordsOnly": True,
                "defaultRegisterRole": True,
            })
    if not any(role["id"] == "employee" for role in defs):
        defs.insert(0, {
            "id": "employee",
            "label": "Employee",
            "pages": employee_pages or ["dashboard"],
            "canCreate": True,
            "canApprove": False,
            "ownRecordsOnly": True,
            "defaultRegisterRole": True,
        })
    if not any(role["id"] == "admin" for role in defs):
        defs.append({
            "id": "admin",
            "label": "Admin",
            "pages": ["*"],
            "canCreate": True,
            "canApprove": True,
            "ownRecordsOnly": False,
            "defaultRegisterRole": False,
        })
    return defs


def _names_from_rows(rows: List[Dict[str, Any]], owner_field: str) -> List[str]:
    names: List[str] = []
    for row in rows:
        value = str(row.get(owner_field) or "").strip()
        if value and value not in names:
            names.append(value)
    return names or ["Asha Rao", "Vikram Shah", "Meera Iyer", "Rohan Das"]


def _match_sample_name(username: str, names: List[str]) -> Optional[str]:
    """Map a short login (asha) onto a sample record name (Asha Rao) when it fits."""
    user = (username or "").lower()
    for name in names:
        slug = _slug_user(name)
        if slug == user or slug.startswith(user) or user.startswith(slug):
            return name
    return None


def _synthetic_users(
    role_ids: List[str],
    rows: List[Dict[str, Any]],
    owner_field: str,
    named: List[Dict[str, str]],
) -> List[Dict[str, str]]:
    names = _names_from_rows(rows, owner_field)
    users: List[Dict[str, str]] = []
    seen = set()

    for user in named:
        entry = dict(user)
        # Prompt credentials often use short usernames; keep the password, use the sample display name.
        if entry.get("role") == "employee" or entry.get("role") not in {"admin"}:
            matched = _match_sample_name(entry["username"], names)
            if matched:
                entry["name"] = matched
        if entry["username"] not in seen:
            users.append(entry)
            seen.add(entry["username"])

    if "admin" in role_ids and "admin" not in seen:
        users.insert(0, {
            "username": "admin",
            "password": "admin123",
            "name": "Admin User",
            "role": "admin",
        })
        seen.add("admin")

    used_names = {user["name"].strip().lower() for user in users if user.get("role") == "employee"}
    if "employee" in role_ids:
        for name in names[:4]:
            if name.strip().lower() in used_names:
                continue
            username = _slug_user(name)
            if username in seen or username == "admin":
                username = f"{username}1"
            if username in seen:
                continue
            seen.add(username)
            used_names.add(name.strip().lower())
            users.append({
                "username": username,
                "password": _password_for(username),
                "name": name,
                "role": "employee",
            })

    if "employee" in role_ids and not any(user["role"] == "employee" for user in users):
        users.append({
            "username": "employee",
            "password": "employee123",
            "name": names[0],
            "role": "employee",
        })
    return users[:12]


def build_auth_model(
    requirement: str,
    template: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    if not wants_app_auth(requirement, template):
        return None

    columns = [str(c) for c in (template.get("columns") or []) if str(c).strip()]
    rows = [row for row in (template.get("rows") or []) if isinstance(row, dict)]
    page_ids = [
        re.sub(r"[^a-z0-9]+", "_", str(page.get("id") or page.get("title") or "").lower()).strip("_")
        for page in (template.get("pages") or [])
    ]
    page_ids = [pid for pid in page_ids if pid]
    owner_field = _owner_field(columns)
    role_ids = _roles_from_prompt(requirement)
    named = _parse_named_credentials(requirement)
    users = _synthetic_users(role_ids, rows, owner_field, named)
    roles = _role_defs(role_ids, page_ids)

    demos = [
        f"{user['username']} / {user['password']} ({user['role'].title()})"
        for user in users[:4]
    ]
    return {
        "enabled": True,
        "allowRegister": True,
        "ownerField": owner_field,
        "roles": roles,
        "users": users,
        "demoHint": "Demo logins: " + " · ".join(demos),
        "seed": f"{template.get('appName') or 'app'}:{len(users)}:{users[0]['username'] if users else ''}",
    }
