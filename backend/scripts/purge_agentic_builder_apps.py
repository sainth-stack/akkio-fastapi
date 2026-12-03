#!/usr/bin/env python3
"""Delete Agentic Builder records and related MongoDB data (fullstack / all builder apps)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

import os
from pymongo import MongoClient

_uri = os.environ.get("MONGODB_URI", "").strip()
_db_name = os.environ.get("MONGODB_DB_NAME", "akkio").strip()

BUILDER_COLLECTIONS = (
    "builder_apps",
    "app_builder_deployments",
    "app_builder_codegen_sessions",
    "builder_app_jobs",
)


def get_db():
    if not _uri:
        raise SystemExit("MONGODB_URI is not set in backend/.env")
    client = MongoClient(_uri)
    return client[_db_name]


def _is_fullstack(doc: dict) -> bool:
    meta = doc.get("metadata") or {}
    if isinstance(meta, dict):
        kind = str(meta.get("builder_kind") or "").strip().lower()
        if kind == "fullstack":
            return True
    pn = str(doc.get("project_name") or "").lower()
    return pn.startswith("fullstack_app_")


def _purge_related(db, *, app_ids: list[int], project_names: list[str], confirm: bool) -> dict[str, int]:
    counts: dict[str, int] = {}
    apps_coll = db["builder_apps"]
    dep_coll = db["app_builder_deployments"]
    sess_coll = db["app_builder_codegen_sessions"]
    jobs_coll = db["builder_app_jobs"]
    rows_coll = db["dynamic_app_rows"]

    projects = [p for p in project_names if p]
    if confirm:
        for aid in app_ids:
            dep_coll.delete_many({"app_id": aid})
            sess_coll.delete_many({"app_id": aid})
            jobs_coll.delete_many({"app_id": aid})
            res = apps_coll.delete_one({"id": aid})
            counts["builder_apps"] = counts.get("builder_apps", 0) + res.deleted_count

        if projects:
            r = rows_coll.delete_many({"project_id": {"$in": projects}})
            counts["dynamic_app_rows"] = r.deleted_count
            r = sess_coll.delete_many({"project_name": {"$in": projects}})
            counts["app_builder_codegen_sessions"] = counts.get("app_builder_codegen_sessions", 0) + r.deleted_count
    else:
        counts["builder_apps"] = len(app_ids)
        counts["app_builder_deployments"] = sum(
            dep_coll.count_documents({"app_id": aid}) for aid in app_ids
        )
        counts["app_builder_codegen_sessions"] = (
            sess_coll.count_documents({"app_id": {"$in": app_ids}})
            + (sess_coll.count_documents({"project_name": {"$in": projects}}) if projects else 0)
        )
        counts["builder_app_jobs"] = jobs_coll.count_documents({"app_id": {"$in": app_ids}})
        if projects:
            counts["dynamic_app_rows"] = rows_coll.count_documents({"project_id": {"$in": projects}})

    return counts


def _purge_orphan_sessions(db, *, confirm: bool) -> int:
    """Remove codegen sessions/jobs with no matching builder_apps row (stale pipeline data)."""
    apps_coll = db["builder_apps"]
    sess_coll = db["app_builder_codegen_sessions"]
    jobs_coll = db["builder_app_jobs"]
    existing_ids = [int(d["id"]) for d in apps_coll.find({}, {"id": 1}) if d.get("id") is not None]
    filt = {"app_id": {"$exists": True, "$nin": existing_ids}}
    stale = sess_coll.count_documents(filt) + jobs_coll.count_documents(filt)
    if not confirm:
        return stale
    n = sess_coll.delete_many(filt).deleted_count
    n += jobs_coll.delete_many(filt).deleted_count
    return n


def main() -> int:
    parser = argparse.ArgumentParser(description="Purge Agentic Builder apps from MongoDB")
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Actually delete (default is dry-run list only)",
    )
    parser.add_argument(
        "--all-builder",
        action="store_true",
        help="Delete every row in builder_apps (not only fullstack / agentic)",
    )
    parser.add_argument("--user-id", type=int, default=None, help="Limit deletes to this user_id")
    parser.add_argument(
        "--orphans",
        action="store_true",
        help="Also delete codegen sessions/jobs whose app_id no longer exists",
    )
    args = parser.parse_args()

    db = get_db()
    apps_coll = db["builder_apps"]

    query: dict = {}
    if args.user_id is not None:
        query["user_id"] = args.user_id

    docs = list(apps_coll.find(query))
    if not args.all_builder:
        docs = [d for d in docs if _is_fullstack(d)]

    if not docs:
        print("No matching builder apps found.")
        if args.orphans:
            n = _purge_orphan_sessions(db, confirm=args.confirm)
            print(f"Orphan session/job records: {n}")
        return 0

    print(f"Found {len(docs)} app(s) to remove:")
    app_ids: list[int] = []
    project_names: list[str] = []
    for d in docs:
        aid = int(d["id"])
        app_ids.append(aid)
        pn = str(d.get("project_name") or "")
        if pn:
            project_names.append(pn)
        print(
            f"  id={aid} user_id={d.get('user_id')} "
            f"name={d.get('name')!r} project={pn!r}"
        )

    counts = _purge_related(
        db,
        app_ids=app_ids,
        project_names=project_names,
        confirm=args.confirm,
    )
    print("\nRelated documents:")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")

    if args.orphans:
        n = _purge_orphan_sessions(db, confirm=args.confirm)
        print(f"  orphan sessions/jobs: {n}")

    if not args.confirm:
        print("\nDry run — pass --confirm to delete.")
        return 0

    print("\nPurge complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())