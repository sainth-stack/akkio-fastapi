"""Create the dataset and RAG policy when the user did not upload them.

Both run while the coding agents are building, and only the missing pieces are created.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Awaitable, Callable, Dict, List, Optional

logger = logging.getLogger("app_builder")

Emit = Callable[[Dict[str, Any]], Awaitable[None]]

DATASET_AGENT = "dataset_agent"
RAG_AGENT = "rag_document_agent"

_DATASET_SYSTEM = """You create a realistic sample dataset for a business application.
Return JSON only, with this shape:
{"columns": ["field_one", "field_two"], "rows": [{"field_one": "value", "field_two": 12}]}
Use 4 to 8 columns named in snake_case. Use 16 to 24 rows. Include dates, categories, and numbers that fit the application.
Do not invent people's personal data. No markdown."""


def _has_rows(upload: Any) -> bool:
    return isinstance(upload, dict) and bool(upload.get("rows"))


def _has_rag(upload: Any) -> bool:
    return isinstance(upload, dict) and bool(str(upload.get("text") or "").strip())


def _llm_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text") or ""))
        return "\n".join(part for part in parts if part).strip()
    return str(content or "").strip()


def _parse_dataset(text: str) -> Optional[Dict[str, Any]]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        try:
            from json_repair import repair_json

            data = json.loads(repair_json(raw))
        except Exception:
            return None
    if not isinstance(data, dict):
        return None
    columns = [str(c).strip() for c in (data.get("columns") or []) if str(c).strip()]
    rows_in = data.get("rows") if isinstance(data.get("rows"), list) else []
    rows: List[Dict[str, Any]] = []
    for row in rows_in[:40]:
        if not isinstance(row, dict):
            continue
        cleaned = {col: row.get(col, "") for col in columns} if columns else dict(row)
        if any(str(v).strip() for v in cleaned.values()):
            rows.append(cleaned)
    if not columns and rows:
        columns = [str(k) for k in rows[0].keys()]
    if len(columns) < 2 or len(rows) < 4:
        return None
    return {
        "filename": "generated-dataset.csv",
        "columns": columns[:8],
        "rows": [{col: row.get(col, "") for col in columns[:8]} for row in rows],
        "generated": True,
    }


def fallback_dataset(requirement: str) -> Dict[str, Any]:
    """Deterministic rows so the app still has a dataset when the model is unavailable."""
    from app_builder.services.generic_dataset_builder import _cell_value, _seed

    blob = (requirement or "operations").lower()
    columns = ["record_id", "category", "status", "amount", "recorded_on"]
    if "inventory" in blob or "stock" in blob or "warehouse" in blob:
        columns = ["sku", "warehouse", "stock_qty", "reorder_level", "unit_cost", "month"]
    elif "ticket" in blob or "support" in blob or "customer" in blob:
        columns = ["ticket_id", "category", "status", "priority", "opened_on"]
    elif "order" in blob or "sales" in blob or "purchase" in blob:
        columns = ["order_id", "customer", "status", "amount", "ordered_on"]
    rng = _seed(requirement or "dataset")
    rows = []
    for i in range(16):
        rows.append({col: _cell_value(col, i, rng, col) for col in columns})
    return {
        "filename": "generated-dataset.csv",
        "columns": columns,
        "rows": rows,
        "generated": True,
    }


def fallback_policy(requirement: str, domain: str = "") -> Dict[str, Any]:
    from app_builder.services.app_data_rag import _policy_subject
    from app_builder.services.prompt_rag_upload import chunk_text

    industry = {"manufacturing": "Manufacturing", "retail": "Retail"}.get((domain or "").lower(), "")
    subject = _policy_subject(requirement)
    title = " ".join(part for part in (industry, subject, "Policy") if part)
    text = (
        f"{title}\n\n"
        "This draft was created because no policy document was uploaded. "
        "The in-app assistant answers from this document.\n\n"
        "Policy statements\n"
        f"Work described by this app must follow the {subject.lower()} rules in the application request.\n\n"
        "Procedures\n"
        "Record each request, check it against these rules, and keep the decision with the record.\n\n"
        "Responsibilities\n"
        "The process owner keeps the rules current. Supervisors review exceptions.\n\n"
        "KPIs\n"
        "Track open items, items waiting for approval, and items closed on time.\n\n"
        "Approval matrix\n"
        "Routine items are approved by the supervisor. Exceptions go to the process owner.\n\n"
        "Compliance requirements\n"
        "Keep an audit trail of approvals and changes.\n\n"
        f"Application request:\n{(requirement or '').strip()[:1500]}"
    )
    name = "_".join(filter(None, (industry, subject.replace(" ", "_"), "Policy")))
    return {"filename": f"{name or 'Policy'}.txt", "text": text, "chunks": chunk_text(text), "generated": True}


async def _emit(emit: Optional[Emit], payload: Dict[str, Any]) -> None:
    if emit:
        await emit(payload)


async def _make_dataset(
    requirement: str,
    *,
    use_llm: bool,
    user_email: Optional[str],
    model_name: Optional[str],
    llm: Any,
) -> Dict[str, Any]:
    if use_llm:
        try:
            if llm is None:
                from llm_helper import get_llm_for_user

                llm = get_llm_for_user(
                    user_email=user_email,
                    model_name=model_name or None,
                    temperature=0.4,
                    max_tokens=2500,
                )
            from langchain_core.messages import HumanMessage, SystemMessage

            response = await llm.ainvoke([
                SystemMessage(content=_DATASET_SYSTEM),
                HumanMessage(content=f"Application request:\n{(requirement or '').strip()[:8000]}"),
            ])
            parsed = _parse_dataset(_llm_text(response))
            if parsed:
                return parsed
        except Exception as exc:
            logger.warning("[missing docs] dataset model failed: %s", exc)
    return fallback_dataset(requirement)


async def _make_policy(
    requirement: str,
    *,
    domain: str,
    use_llm: bool,
    user_email: Optional[str],
    model_name: Optional[str],
    llm: Any,
) -> Dict[str, Any]:
    if use_llm:
        try:
            from app_builder.services.app_data_rag import generate_policy_document

            if llm is None and user_email:
                from llm_helper import get_llm_for_user

                llm = get_llm_for_user(
                    user_email=user_email,
                    model_name=model_name or None,
                    temperature=0.3,
                    max_tokens=6000,
                )
            return await generate_policy_document(
                requirement,
                domain=domain,
                model_name=model_name,
                llm=llm,
            )
        except Exception as exc:
            logger.warning("[missing docs] policy model failed: %s", exc)
    return fallback_policy(requirement, domain)


async def create_missing_build_docs(
    plan_json: Optional[Dict[str, Any]],
    *,
    requirement: str,
    domain: str = "",
    emit: Optional[Emit] = None,
    user_email: Optional[str] = None,
    model_name: Optional[str] = None,
    use_llm: bool = True,
    llm: Any = None,
) -> Dict[str, Any]:
    """Fill source_upload and rag_upload only when the user did not provide them."""
    plan = dict(plan_json or {})
    need_data = not _has_rows(plan.get("source_upload"))
    need_rag = not _has_rag(plan.get("rag_upload"))
    if not need_data and not need_rag:
        return plan

    if need_data:
        await _emit(emit, {
            "event": "agent_start",
            "agent": DATASET_AGENT,
            "message": "No data file was uploaded. Creating the dataset in the background.",
        })
    if need_rag:
        await _emit(emit, {
            "event": "agent_start",
            "agent": RAG_AGENT,
            "message": "No RAG document was uploaded. Creating the policy document in the background.",
        })

    async def dataset_job() -> Optional[Dict[str, Any]]:
        if not need_data:
            return None
        await _emit(emit, {
            "event": "agent_progress",
            "agent": DATASET_AGENT,
            "message": "Writing sample rows that match your app.",
        })
        return await _make_dataset(
            requirement, use_llm=use_llm, user_email=user_email, model_name=model_name, llm=llm,
        )

    async def policy_job() -> Optional[Dict[str, Any]]:
        if not need_rag:
            return None
        await _emit(emit, {
            "event": "agent_progress",
            "agent": RAG_AGENT,
            "message": "Writing the policy the assistant will answer from.",
        })
        return await _make_policy(
            requirement,
            domain=domain,
            use_llm=use_llm,
            user_email=user_email,
            model_name=model_name,
            llm=llm,
        )

    dataset, policy = await asyncio.gather(dataset_job(), policy_job())

    if dataset:
        plan["source_upload"] = dataset
        await _emit(emit, {
            "event": "agent_complete",
            "agent": DATASET_AGENT,
            "message": f"Dataset created: {len(dataset['rows'])} rows. It will appear in the app.",
            "data": {"filename": dataset["filename"], "rows": len(dataset["rows"]), "generated": True},
        })
    if policy:
        plan["rag_upload"] = policy
        await _emit(emit, {
            "event": "agent_complete",
            "agent": RAG_AGENT,
            "message": f"Policy document created: {policy.get('filename')}. The app will show it.",
            "data": {"filename": policy.get("filename"), "generated": True},
        })

    await _emit(emit, {
        "event": "required_docs_ready",
        "data": {
            "source_upload": plan.get("source_upload") if need_data else None,
            "rag_upload": plan.get("rag_upload") if need_rag else None,
        },
    })
    return plan
