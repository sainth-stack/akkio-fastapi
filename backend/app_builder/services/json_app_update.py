"""Chat updates for json_app projects: request -> edit operations -> data.json -> rebuilt preview."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from app_builder.services.json_app_edits import apply_edits
from app_builder.services.kpi_agents import _source_rows

logger = logging.getLogger("app_builder")

DATA_JSON = "frontend/src/mock/data.json"
TOKENS_TS = "frontend/src/theme/tokens.ts"
AGENT = "update_code_agent"

_SYSTEM = """You turn a user's change request for an existing dashboard app into edit operations.
Reply with one JSON object and nothing else:
{"operations": [...], "unsupported": ["part of the request that no operation covers, and why"]}

Operations ("page" is a page title from the app; leave it out for the Dashboard):
- {"op":"add_agent","name":"Quality Agent","purpose":"one sentence on what it detects","focus_label":"Failed Inspections","filters":[...]}
- {"op":"remove_agent","name":"..."}
- {"op":"add_kpi","page":"Dashboard","label":"...","aggregate":"...","field":"...","multiply_by":"...","filters":[...],"format":"..."}
  Also used to change how an existing KPI is calculated (same label).
- {"op":"remove_kpi","page":"...","label":"..."}
- {"op":"add_chart","page":"...","title":"...","chart_type":"bar|line|pie","group_by":"column","aggregate":"...","field":"...","filters":[...],"series_name":"..."}
- {"op":"add_table","page":"...","title":"...","columns":["..."],"filters":[...]}
- {"op":"add_text","page":"...","text":"..."}
- {"op":"remove_block","page":"...","title":"chart or table title"}
- {"op":"add_page","title":"...","subtitle":"..."}   then add widgets to it with later operations
- {"op":"remove_page","page":"..."}
- {"op":"rename","target":"app|page|agent|kpi|block","from":"...","to":"...","page":"page holding the kpi or block"}
- {"op":"set_theme","colors":{"primary":"#rrggbb"},"chart_palette":["#rrggbb"],"font":"...","sidebar":"light|brand"}
  Color names: primary, primaryDark, primaryLight, secondary, background, surface, text, muted, danger, success, warning, info, border.
  When primary changes, also give matching primaryDark and primaryLight.

aggregate: count, count_distinct, sum, avg, min, max, percent_of_rows (share of all records that match the filters).
"field" is required for everything except count and percent_of_rows. "multiply_by" is optional and multiplies each record by a second column (quantity x price).
filters: [{"field":"column","op":"eq|ne|gt|gte|lt|lte|contains|in|not_empty","value":...}]. Use "value_field":"column" in place of "value" to compare two columns. All filters must match.
format: number, percent, inr, usd, days, hours.

Every add_agent, add_kpi, add_chart and add_page also needs "supported": true or false. It is true only when the listed columns really
measure what the name says. Customer churn from a stock table is false. Quality issues without an inspection, defect or
rejection column is false. Low stock from stock and reorder columns is true.
A page is true only when charts, tables, KPIs and text can make it. Login, settings, forms and checkout pages are false.

Rules:
- Use only the columns listed. Copy names and category values exactly. Never supply a computed value yourself; the app calculates it.
- If the user asks for "a new KPI" or "a new agent" without saying which, choose a useful one that the columns directly measure and that the app does not already have. Name it after what its filters select (for example "Overstock Agent", "Total Units in Stock"), not after a topic the data does not cover.
- When a KPI, chart or table name exists on several pages and the user names no page, use the Dashboard one.
- Give an agent filters that select the records it should flag, whenever the columns allow it.
- Do everything the request asks for and nothing it does not ask for.
- If a requested number cannot be calculated from the columns, put it in "unsupported". Do not substitute another metric.
- Layout or behavior changes that no operation covers (custom components, animations, login, new integrations) go in "unsupported"."""


def is_json_app_definition(defn: Any) -> bool:
    return bool(
        isinstance(defn, dict)
        and isinstance(defn.get("meta"), dict)
        and isinstance(defn.get("pages"), list)
        and defn["pages"]
        and isinstance(defn.get("navigation"), list)
    )


def describe_app(defn: Dict[str, Any]) -> str:
    """What the model needs to know: screens, widgets, agents, columns. No full dataset."""
    meta = defn.get("meta") or {}
    lines = [f"App: {meta.get('appName')}", "", "Pages:"]
    for page in defn.get("pages") or []:
        kind = " (agent screen)" if page.get("kind") == "agent" else ""
        lines.append(f"- {page.get('title')}{kind}")
        for block in page.get("blocks") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "kpiRow":
                labels = [str(i.get("label")) for i in block.get("items") or [] if isinstance(i, dict)]
                lines.append(f"    KPIs: {', '.join(labels)}")
            elif block.get("title"):
                lines.append(f"    {block.get('type')}: {block.get('title')}")
    agents = [a for a in meta.get("agents") or [] if isinstance(a, dict)]
    if agents:
        lines += ["", "Agents:"] + [f"- {a.get('name')}: {a.get('objective') or ''}" for a in agents]
    theme = defn.get("theme") or {}
    lines += ["", f"Theme: primary {theme.get('primary')}, background {theme.get('background')}, font {theme.get('fontFamily')}"]

    rows = _source_rows(defn)
    lines += ["", f"Data: {len(rows)} records. Columns:"]
    for field in list(rows[0].keys())[:60] if rows else []:
        values: List[str] = []
        for row in rows:
            value = row.get(field)
            if value not in (None, "") and str(value)[:40] not in values:
                values.append(str(value)[:40])
            if len(values) > 12:
                break
        shown = ", ".join(values[:12]) + (", …" if len(values) > 12 else "")
        lines.append(f"- {field}: {shown}")
    return "\n".join(lines)


def _parse_plan(text: str) -> Dict[str, Any]:
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in the reply")
    plan = json.loads(body[start : end + 1])
    if not isinstance(plan, dict) or not isinstance(plan.get("operations", []), list):
        raise ValueError("'operations' must be a list")
    unsupported = plan.get("unsupported") if isinstance(plan.get("unsupported"), list) else []
    unsupported = [str(u) for u in unsupported if str(u).strip()]
    operations = []
    for op in plan.get("operations") or []:
        if not isinstance(op, dict):
            continue
        if op.pop("supported", True) is False:
            name = str(op.get("label") or op.get("name") or op.get("title") or op.get("op"))
            if not any(name.lower() in u.lower() for u in unsupported):
                unsupported.append(f"{name}: the app data has no columns that measure this.")
            continue
        operations.append(op)
    return {"operations": operations, "unsupported": unsupported}


async def _ask(llm: Any, messages: List[Any]) -> Tuple[Dict[str, Any], str]:
    from langchain_core.messages import AIMessage, HumanMessage

    from app_builder.services.app_data_rag import _llm_text

    text = _llm_text(await llm.ainvoke(messages))
    try:
        return _parse_plan(text), text
    except ValueError as exc:
        retry = [*messages, AIMessage(content=text or "(empty)"),
                 HumanMessage(content=f"That was not usable: {exc}. Reply with the JSON object only.")]
        text = _llm_text(await llm.ainvoke(retry))
        try:
            return _parse_plan(text), text
        except ValueError as again:
            raise ValueError("The model did not return a usable list of changes. Please try again.") from again


async def plan_and_apply(
    defn: Dict[str, Any], user_request: str, llm: Any
) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """Returns (definition, changes made, parts not done). One correction round for rejected operations."""
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    messages: List[Any] = [
        SystemMessage(content=_SYSTEM),
        HumanMessage(content=f"{describe_app(defn)}\n\nChange request:\n{user_request.strip()}"),
    ]
    plan, reply = await _ask(llm, messages)
    out, done, failed = apply_edits(defn, plan["operations"])
    not_done = list(plan["unsupported"])
    if failed:
        problems = "\n".join(f"- {json.dumps(op, ensure_ascii=False)}: {reason}" for op, reason in failed)
        messages += [
            AIMessage(content=reply),
            HumanMessage(content=(
                "These operations were rejected; the others are already applied:\n" + problems +
                "\nReturn corrected versions of only the rejected operations. If one cannot be done with the "
                "listed columns and pages, leave it out and explain it in \"unsupported\"."
            )),
        ]
        try:
            fix, _ = await _ask(llm, messages)
            out, more, still = apply_edits(out, fix["operations"])
            done += more
            not_done += [u for u in fix["unsupported"] if u not in not_done] + [reason for _, reason in still]
            if not fix["operations"] and not fix["unsupported"]:
                not_done += [reason for _, reason in failed]
        except Exception as exc:
            logger.warning("[json_app_update] correction round failed: %s", exc)
            not_done += [reason for _, reason in failed]
    return out, done, not_done


def _rebuild_preview(project_root: str, project_name: str) -> Tuple[bool, str]:
    """Fast rebuild with the packages already installed. The Run flow covers every other case."""
    from api.app_creator.vite_build import run_vite_build

    frontend = os.path.join(project_root, "frontend")
    if not os.path.isdir(os.path.join(frontend, "node_modules", "vite")):
        return False, "packages are not installed yet"
    dist, err, _ = run_vite_build(frontend, project_name, install=False)
    return bool(dist), err or ""


async def run_json_app_update(
    *,
    project_name: str,
    project_root: str,
    user_request: str,
    websocket: Any = None,
    rag_upload: Optional[Dict[str, Any]] = None,
    source_upload: Optional[Dict[str, Any]] = None,
    model_name: Optional[str] = None,
    llm: Any = None,
    rebuild: Optional[Callable[[str, str], Tuple[bool, str]]] = None,
) -> Optional[Dict[str, Any]]:
    """Apply a chat request to a json_app project. Returns None when the project is not one."""
    from app_builder.schemas.app_definition import AppDefinition
    from app_builder.services.data_import_service import load_data_json_from_project
    from app_builder.services.file_writer import write_project_file

    try:
        defn = load_data_json_from_project(project_root)
    except ValueError as exc:
        return {"status": "error", "message": f"The app definition (data.json) is not valid JSON: {exc}"}
    if not is_json_app_definition(defn):
        return None

    async def say(message: str, event: str = "agent_progress") -> None:
        if websocket is None:
            return
        try:
            await websocket.send_text(json.dumps({"event": event, "agent": AGENT, "message": message}))
        except Exception:
            logger.debug("[json_app_update] progress not sent", exc_info=True)

    await say("Working out what to change...", "agent_start")
    changes: List[str] = []
    updated = defn
    if source_upload and source_upload.get("rows"):
        from app_builder.services.prompt_source_upload import apply_uploaded_source

        updated = apply_uploaded_source(
            updated, source_upload, requirement=str(defn["meta"].get("requirement") or "")
        )
        changes.append(f"The app now uses the {len(source_upload['rows'])} rows from {source_upload.get('filename') or 'the attached file'}")
    if rag_upload and str(rag_upload.get("text") or "").strip():
        from app_builder.services.prompt_rag_upload import apply_rag_upload_to_definition

        updated = apply_rag_upload_to_definition(updated, rag_upload)
        changes.append(f"The assistant now answers from {rag_upload.get('filename') or 'the attached document'}")

    if llm is None:
        from llm_helper import get_llm_for_user

        llm = get_llm_for_user(None, model_name=model_name or None, temperature=0.1, max_tokens=4000)
    updated, done, not_done = await plan_and_apply(updated, user_request, llm)
    changes += done
    if not changes:
        reason = " ".join(not_done) or "No change could be worked out from that request. Name the KPI, agent, chart or page to change."
        return {"status": "error", "message": f"Nothing was changed. {reason}", "not_done": not_done}
    for change in changes:
        await say(f"✓ {change}")

    AppDefinition.model_validate(updated)
    files = {DATA_JSON: json.dumps(updated, indent=2, ensure_ascii=False)}
    if (updated.get("theme") or {}) != (defn.get("theme") or {}):
        from app_builder.services.json_app_generator import _tokens_ts_from_theme

        files[TOKENS_TS] = _tokens_ts_from_theme(updated["theme"])
    for path, content in files.items():
        write_project_file(project_name, path, content)

    await say("Rebuilding the app preview...")
    built, why = await asyncio.to_thread(rebuild or _rebuild_preview, project_root, project_name)
    if not built:
        logger.info("[json_app_update] quick rebuild not used for %s: %s", project_name, why)
    return {
        "status": "success",
        "updated_code_dict": files,
        "files_updated": list(files),
        "changes": changes,
        "not_done": not_done,
        "preview_rebuilt": built,
        "message": "\n".join(f"• {c}" for c in changes),
    }
