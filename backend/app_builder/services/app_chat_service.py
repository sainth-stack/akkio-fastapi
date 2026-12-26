"""Chat over generated app data (RAG context + server LLM API key)."""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from app_builder.services.app_data_rag import (
    CHAT_SYSTEM_TEMPLATE,
    ECOMMERCE_CHAT_SYSTEM_TEMPLATE,
    build_rag_context,
    load_project_app_definition,
    _is_ecommerce_definition,
)

logger = logging.getLogger("app_builder")

PREDICT_CHAT_SYSTEM = """You are an operations analyst for "{app_name}".
Use ONLY the live app context and the server forecast JSON below. Numbers in the forecast are authoritative.

--- Live app context (RAG) ---
{context}

--- Real-time forecast (just computed for this message) ---
{prediction_json}

Explain the forecast for the user's question. State risk level, key predicted metrics, and what changed vs baseline if scenario_notes exist.
If scenario_notes is empty, say the forecast used current dashboard KPIs as baseline.
Keep it concise (bullet points OK). Do not invent metrics outside the JSON."""


def _is_predict_intent(text: str) -> bool:
    low = (text or "").lower()
    return bool(re.search(r"\b(predict|forecast|what.?if|projection|scenario)\b", low))


async def answer_app_chat(
    project_id: str,
    messages: List[Dict[str, str]],
    *,
    page_id: Optional[str] = None,
    app_definition: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    defn = app_definition or load_project_app_definition(project_id)
    if not defn:
        raise ValueError("App definition not found for this project.")

    last_user = ""
    for m in reversed(messages):
        if (m.get("role") or "").lower() == "user":
            last_user = str(m.get("content") or "")
            break

    low = (last_user or "").lower()
    if re.search(r"\b(download|export)\b.*\b(rag|context|data)\b", low) or re.search(
        r"\brag data\b", low
    ):
        return {
            "content": (
                "Use **Download RAG data (PDF)** in this chat panel to export the grounded context "
                "(KPIs, charts, tables, and catalog data) used for answers."
            )
        }

    from app_builder.services.sap_ticket_chat import is_sap_ticket_app

    predict_mode = _is_predict_intent(last_user)
    meta = defn.get("meta") or {}
    app_name = str(meta.get("appName") or "Dashboard")

    if is_sap_ticket_app(defn):
        from app_builder.services.sap_ticket_chat import (
            SAP_TICKET_CHAT_SYSTEM,
            _answer_count,
            _ticket_rows,
            build_sap_similarity_hints,
        )

        rows = _ticket_rows(defn)
        from app_builder.services.sap_ticket_chat import answer_solution_only

        solution_only = answer_solution_only(defn, messages)
        if solution_only:
            from app_builder.services.llm_observability_store import build_observability_event

            return {
                "content": solution_only,
                "observability": build_observability_event(
                    source="sap_ticket_chat",
                    model="rag/solution-only",
                    prompt=last_user,
                    output=solution_only,
                    llm_response_obj=None,
                ),
            }

        count_answer = _answer_count(last_user, rows)
        if count_answer:
            from app_builder.services.llm_observability_store import build_observability_event

            return {
                "content": count_answer,
                "observability": build_observability_event(
                    source="sap_ticket_chat",
                    model="rules/count",
                    prompt=last_user,
                    output=count_answer,
                    llm_response_obj=None,
                ),
            }
        _, _, hints = build_sap_similarity_hints(defn, messages)
        context = build_rag_context(defn, last_user or "similarity", focus_page_id=page_id)
        system = SAP_TICKET_CHAT_SYSTEM.format(
            app_name=app_name,
            similarity_hints=hints,
            context=context,
        )
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
        from llm_config import get_llm_config
        from llm_helper import get_llm_for_user

        llm_cfg = get_llm_config(None)
        if not (llm_cfg.get("api_key") or "").strip():
            raise ValueError(
                "No LLM API key on the server. Set OPENAI_API_KEY in akkio-fastapi/.env and restart."
            )
        llm = get_llm_for_user(user_email=None, temperature=0.2)
        lc_messages: List[Any] = [SystemMessage(content=system)]
        for m in messages[-12:]:
            role = (m.get("role") or "user").lower()
            content = str(m.get("content") or "").strip()
            if not content:
                continue
            if role == "assistant":
                lc_messages.append(AIMessage(content=content))
            elif role == "user":
                lc_messages.append(HumanMessage(content=content))
        response = await llm.ainvoke(lc_messages)
        content = str(getattr(response, "content", response) or "").strip()
        model = str(llm_cfg.get("model") or getattr(llm, "model_name", None) or "gpt-4o-mini")
        from app_builder.services.llm_observability_store import build_observability_event

        return {
            "content": content,
            "observability": build_observability_event(
                source="sap_ticket_chat",
                model=model,
                prompt=last_user,
                output=content,
                llm_response_obj=response,
            ),
        }

    from app_builder.services.app_data_query_agent import enrich_rag_with_query_context, try_compute_answer
    from app_builder.services.prompt_rag_upload import answer_from_uploaded_rag

    knowledge = answer_from_uploaded_rag(defn, last_user)
    if knowledge:
        from app_builder.services.llm_observability_store import build_observability_event

        return {
            "content": knowledge,
            "observability": build_observability_event(
                source="uploaded_rag",
                model="rag/uploaded-document",
                prompt=last_user,
                output=knowledge,
                llm_response_obj=None,
            ),
        }

    computed = try_compute_answer(defn, last_user)
    low_user = last_user.lower()
    policy_question = bool(
        re.search(
            r"\b(policy|policies|procedure|sop|compliance|approval|manual|handbook|regulation)\b",
            low_user,
        )
    )
    solution_question = bool(
        re.search(r"\bvls-\d+\b", last_user, re.I)
        and re.search(r"\bsolution\b|\bresolve\b|\bresolution\b|\bproblem\b|\bwhat happened\b|\bhow was\b", low_user)
    )
    if (
        computed
        and not policy_question
        and not solution_question
        and not re.search(r"\bwhy\b|\bexplain\b|\brecommend\b|\bshould we\b", low_user)
    ):
        from app_builder.services.llm_observability_store import build_observability_event

        return {
            "content": computed,
            "observability": build_observability_event(
                source="app_data_query",
                model="pandas/rules",
                prompt=last_user,
                output=computed,
                llm_response_obj=None,
            ),
        }

    context = build_rag_context(
        defn,
        last_user or "overview",
        focus_page_id=page_id,
    )
    extra = enrich_rag_with_query_context(defn, last_user)
    if extra:
        context = f"{context}\n\n---\n\n{extra}"
    if predict_mode and not _is_ecommerce_definition(defn):
        from app_builder.services.synthetic_predict import (
            default_features_from_definition,
            parse_numeric_features_from_prompt,
            run_live_prediction,
        )

        baseline = default_features_from_definition(defn)
        parsed = parse_numeric_features_from_prompt(last_user, baseline)
        prediction = run_live_prediction(defn, features=parsed, prompt=last_user)
        system = PREDICT_CHAT_SYSTEM.format(
            app_name=app_name,
            context=context,
            prediction_json=json.dumps(prediction, indent=2),
        )
    elif _is_ecommerce_definition(defn):
        system = ECOMMERCE_CHAT_SYSTEM_TEMPLATE.format(app_name=app_name, context=context)
    else:
        system = CHAT_SYSTEM_TEMPLATE.format(app_name=app_name, context=context)
    rules = ""
    meta = defn.get("meta") if isinstance(defn.get("meta"), dict) else {}
    rules = str(meta.get("assistantInstructions") or "").strip()
    if rules:
        system += (
            "\n\nFollow these assistant rules exactly. If the user pasted a resume or record, "
            "use only that text plus the app data. If something is missing, say it is missing.\n"
            + rules
        )

    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
    from llm_config import get_llm_config
    from llm_helper import get_llm_for_user

    llm_cfg = get_llm_config(None)
    if not (llm_cfg.get("api_key") or "").strip():
        raise ValueError(
            "No LLM API key on the server. Set OPENAI_API_KEY (or ANTHROPIC_API_KEY / GOOGLE_API_KEY) "
            "in akkio-fastapi/.env and restart the API process."
        )
    llm = get_llm_for_user(user_email=None, temperature=0.25)
    lc_messages: List[Any] = [SystemMessage(content=system)]
    for m in messages[-12:]:
        role = (m.get("role") or "user").lower()
        content = str(m.get("content") or "").strip()
        if not content:
            continue
        if role == "assistant":
            lc_messages.append(AIMessage(content=content))
        elif role == "user":
            lc_messages.append(HumanMessage(content=content))

    response = await llm.ainvoke(lc_messages)
    content = str(getattr(response, "content", response) or "").strip()
    model = str(llm_cfg.get("model") or getattr(llm, "model_name", None) or "gpt-4o-mini")
    from app_builder.services.llm_observability_store import build_observability_event

    observability = build_observability_event(
        source="app_chat",
        model=model,
        prompt=last_user,
        output=content,
        llm_response_obj=response,
    )
    return {"content": content, "observability": observability}
