"""JSON-only app generation: template + mock/data.json (no LLM TSX)."""
from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, Callable, Dict, Optional

from app_builder.schemas.app_definition import AppDefinition
from app_builder.services.app_definition_generator import (
    hydrate_plan_json,
    resolve_app_definition,
    resolve_app_definition_sync,
)
from app_builder.services.template_app_data import app_data_dict_from_definition
from app_builder.services.json_app_codegen_pipeline import (
    run_app_definition_phase,
    run_coding_phase,
    run_integration_phase,
    run_planner_phase,
    run_styling_phase,
    run_validator_handoff,
)

logger = logging.getLogger("app_builder")


def log_generated_app_schema(defn: AppDefinition) -> None:
    """Print the labels this app actually shipped, so a new prompt is visible in the server console."""
    kpis = []
    columns = []
    for page in defn.pages or []:
        for block in page.blocks or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "kpiRow":
                kpis.extend(
                    str(item.get("label") or item.get("valueKey") or "")
                    for item in (block.get("items") or [])
                    if isinstance(item, dict)
                )
            if block.get("type") == "dataTable":
                columns.extend(
                    str(col.get("header") or col.get("field") or "")
                    for col in (block.get("columns") or [])
                    if isinstance(col, dict)
                )
    predict = []
    cfg = defn.meta.predictConfig if isinstance(defn.meta.predictConfig, dict) else {}
    for field in cfg.get("fields") or []:
        if isinstance(field, dict):
            predict.append(str(field.get("label") or field.get("key") or ""))
    payload = {
        "appName": defn.meta.appName,
        "kpis": [label for label in kpis if label],
        "tableColumns": [label for label in columns if label],
        "predictFields": [label for label in predict if label],
    }
    line = json.dumps(payload, ensure_ascii=False)
    print(f"[app-json] {line}", flush=True)
    logger.info("[app-json] %s", line)

TEMPLATE_NAME = "base-frontend-vite-mui"
_TEMPLATES_BASE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "templates",
)
_TEMPLATE_DIR = os.path.join(_TEMPLATES_BASE, TEMPLATE_NAME)


def load_template_frontend_files() -> Dict[str, str]:
    if not os.path.isdir(_TEMPLATE_DIR):
        logger.error("[json_app] template missing: %s", _TEMPLATE_DIR)
        return {}
    files: Dict[str, str] = {}
    exclude = {"__pycache__", "node_modules", ".git", "dist", "build"}
    for root, dirs, filenames in os.walk(_TEMPLATE_DIR):
        dirs[:] = [d for d in dirs if d not in exclude]
        rel_root = os.path.relpath(root, _TEMPLATE_DIR)
        for fn in filenames:
            if fn.endswith(".pyc") or fn == "base.json":
                continue
            rel = os.path.join(rel_root, fn) if rel_root != "." else fn
            rel = rel.replace("\\", "/")
            if not rel.startswith("frontend/"):
                continue
            try:
                with open(os.path.join(root, fn), encoding="utf-8") as fh:
                    files[rel] = fh.read()
            except OSError:
                pass
    logger.info("[json_app] loaded template | files=%d", len(files))
    return files


def _tokens_ts_from_theme(theme: Any) -> str:
    t = theme.model_dump() if hasattr(theme, "model_dump") else theme
    palette = t.get("chartPalette") or []
    font = (t.get("fontFamily") or "Inter").replace("'", "\\'")
    return f"""/**
 * Design tokens — generated from AppDefinition.theme (edit mock/data.json to restyle).
 */
export const tokens = {{
  primary:        '{t.get("primary", "#1976d2")}',
  primaryDark:    '{t.get("primaryDark", "#1565c0")}',
  primaryLight:   '{t.get("primaryLight", "#42a5f5")}',
  secondary:      '{t.get("secondary", "#9c27b0")}',
  accent:         '#00bcd4',
  background:     '{t.get("background", "#f5f7fb")}',
  surface:        '{t.get("surface", "#ffffff")}',
  text:           '{t.get("text", "#0f172a")}',
  muted:          '{t.get("muted", "#64748b")}',
  border:         '#e2e8f0',
  danger:         '{t.get("danger", "#d32f2f")}',
  success:        '{t.get("success", "#2e7d32")}',
  warning:        '{t.get("warning", "#ed6c02")}',
  info:           '{t.get("info", "#0288d1")}',
  fontFamily:     "'{font}', system-ui, -apple-system, sans-serif",
  chartPalette:   {json.dumps(palette)},
  shellVariant:   '{t.get("shellVariant", "light")}',
  border:         '{t.get("border", "#e2e8f0")}',
}} as const;

export type Tokens = typeof tokens;
"""


def _coerce_plan_texts(
    plan_json: Optional[Dict[str, Any]],
    prd: str,
    uiux: str,
) -> tuple[str, str]:
    prd_text = prd or ""
    uiux_text = uiux or ""
    if plan_json:
        if isinstance(plan_json.get("prd"), dict):
            prd_text = prd_text or json.dumps(plan_json["prd"])
        elif isinstance(plan_json.get("prd"), str):
            prd_text = prd_text or plan_json["prd"]
        if isinstance(plan_json.get("uiux"), dict):
            uiux_text = uiux_text or json.dumps(plan_json["uiux"])
        elif isinstance(plan_json.get("uiux"), str):
            uiux_text = uiux_text or plan_json["uiux"]
    return prd_text, uiux_text


def generate_json_app_files(
    *,
    requirement: str = "",
    prd: str = "",
    uiux: str = "",
    plan_json: Optional[Dict[str, Any]] = None,
    app_name: Optional[str] = None,
    app_definition: Optional[AppDefinition] = None,
    architecture: Optional[Dict[str, Any]] = None,
    design_tokens: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Return full frontend file map: frozen template + mock/data.json + tokens."""
    merged_plan = hydrate_plan_json(
        plan_json,
        architecture=architecture,
        design_tokens=design_tokens,
    )
    from app_builder.services.prompt_source_upload import merge_requirement_embedded_table

    requirement, merged_plan = merge_requirement_embedded_table(requirement or "", merged_plan)
    prd_text, uiux_text = _coerce_plan_texts(merged_plan, prd, uiux)

    definition = app_definition or resolve_app_definition_sync(
        requirement=requirement,
        prd=prd_text,
        uiux=uiux_text,
        plan_json=merged_plan,
        app_name=app_name,
    )

    rag_upload = merged_plan.get("rag_upload") if isinstance(merged_plan, dict) else None
    if isinstance(rag_upload, dict) and str(rag_upload.get("text") or "").strip():
        from app_builder.services.operational_metrics_compute import definition_with_synced_mock
        from app_builder.services.prompt_rag_upload import apply_rag_upload_to_definition

        definition = AppDefinition.model_validate(
            definition_with_synced_mock(
                apply_rag_upload_to_definition(definition.model_dump(mode="json"), rag_upload)
            )
        )

    # Uploaded CSV is the single source of truth, but every block still needs a unique
    # dataKey. Alias shared source_uploaded_template bindings before validation.
    from app_builder.services.operational_metrics_compute import (
        apply_source_data_pipeline,
        definition_with_synced_mock,
        uniquify_block_data_keys,
    )
    from app_builder.services.prompt_source_upload import apply_uploaded_source

    dumped = definition.model_dump(mode="json")
    blueprint = merged_plan.get("blueprint") if isinstance(merged_plan.get("blueprint"), dict) else {}
    others_app = str(blueprint.get("selected_domain") or blueprint.get("domain") or "").lower() in {"others", "other", "general"}
    upload = merged_plan.get("source_upload") if isinstance(merged_plan, dict) else None
    if others_app:
        template = merged_plan.get("dynamic_template") if isinstance(merged_plan.get("dynamic_template"), dict) else None
        if template and template.get("pages"):
            from app_builder.services.dynamic_template_agent import (
                apply_dynamic_template,
                apply_others_user_rows,
            )

            dumped = apply_dynamic_template(dumped, template, requirement or "")
            # A generated sample file must not turn this into a manufacturing data app.
            if isinstance(upload, dict):
                dumped = apply_others_user_rows(dumped, template, upload, requirement or "")
        definition = AppDefinition.model_validate(dumped)
        dumped = definition.model_dump(mode="json")
    elif isinstance(upload, dict) and upload.get("rows"):
        dumped = apply_uploaded_source(
            dumped,
            upload,
            requirement=requirement or "",
            prd=prd_text or "",
        )
        dumped = apply_source_data_pipeline(
            dumped,
            requirement=requirement or "",
            prd=prd_text or "",
            seed_if_empty=False,
            recompute_from_source=True,
        )
    else:
        # Fill any block dataKeys the LLM referenced but left empty.
        from app_builder.services.generic_dataset_builder import ensure_datasets_from_blocks

        definition = ensure_datasets_from_blocks(
            AppDefinition.model_validate(definition_with_synced_mock(dumped))
        )
        dumped = definition.model_dump(mode="json")

    if not others_app:
        from app_builder.services.kpi_agents import apply_kpi_agents

        dumped = apply_kpi_agents(dumped, requirement=requirement or "", prd=prd_text or "")
    # Source upload rebuilds the screens, so the policy page is attached after that.
    # Others keeps the policy for the assistant and does not add a Policy records table.
    if isinstance(rag_upload, dict) and str(rag_upload.get("text") or "").strip():
        if others_app:
            from app_builder.services.dynamic_template_agent import attach_others_knowledge

            dumped = attach_others_knowledge(dumped, rag_upload)
        else:
            from app_builder.services.prompt_rag_upload import apply_rag_upload_to_definition

            dumped = apply_rag_upload_to_definition(dumped, rag_upload)
    definition = AppDefinition.model_validate(
        definition_with_synced_mock(uniquify_block_data_keys(dumped))
    )

    if "llm" in str(definition.meta.generatedBy or "").lower():
        from app_builder.services.generated_data_validation import validate_generated_definition

        try:
            validate_generated_definition(definition)
        except Exception:
            # Last chance: synthesize missing datasets from block metadata, then re-check.
            from app_builder.services.generic_dataset_builder import ensure_datasets_from_blocks

            definition = ensure_datasets_from_blocks(definition)
            definition = AppDefinition.model_validate(
                definition_with_synced_mock(
                    uniquify_block_data_keys(definition.model_dump(mode="json"))
                )
            )
            validate_generated_definition(definition)

    files = load_template_frontend_files()

    files["frontend/src/mock/data.json"] = json.dumps(
        app_data_dict_from_definition(definition), indent=2, ensure_ascii=False
    )
    files["frontend/src/theme/tokens.ts"] = _tokens_ts_from_theme(definition.theme)

    if "frontend/tsconfig.json" in files:
        try:
            tc = json.loads(files["frontend/tsconfig.json"])
            tc.setdefault("compilerOptions", {})["resolveJsonModule"] = True
            files["frontend/tsconfig.json"] = json.dumps(tc, indent=2) + "\n"
        except json.JSONDecodeError:
            pass

    files.pop("frontend/src/pages/DemoPage.tsx", None)

    from app_builder.services.json_app_template_guard import ensure_json_app_renderer

    files, _ = ensure_json_app_renderer(files)
    log_generated_app_schema(definition)

    logger.info(
        "[json_app] definition | pages=%d nav=%d mock_keys=%d",
        len(definition.pages),
        len(definition.navigation),
        len(definition.mock),
    )
    return files


async def run_json_app_codegen(
    *,
    requirement: str,
    plan_json: Optional[Dict[str, Any]],
    project_name: str,
    on_event: Optional[Callable] = None,
    prd: str = "",
    uiux: str = "",
    architecture: Optional[Dict[str, Any]] = None,
    design_tokens: Optional[Dict[str, Any]] = None,
    app_name: Optional[str] = None,
    use_llm: bool = True,
    user_email: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Dict[str, str]:
    """Async entry for codegen WebSocket — LLM AppDefinition from PRD, then bind template."""
    async def emit(payload: Dict[str, Any]) -> None:
        if on_event:
            await on_event(payload)

    merged_plan = hydrate_plan_json(
        plan_json,
        architecture=architecture,
        design_tokens=design_tokens,
    )
    from app_builder.services.prompt_source_upload import merge_requirement_embedded_table

    requirement, merged_plan = merge_requirement_embedded_table(requirement or "", merged_plan)
    prd_text, uiux_text = _coerce_plan_texts(merged_plan, prd, uiux)

    from app_builder.services.app_definition_generator import resolve_app_display_name

    display_name = resolve_app_display_name(
        requirement=requirement,
        prd=prd_text,
        plan_json=merged_plan,
        app_name=app_name or project_name,
    )
    blueprint0 = merged_plan.get("blueprint") if isinstance(merged_plan.get("blueprint"), dict) else {}
    sap_track = str(blueprint0.get("selected_domain") or blueprint0.get("domain") or "").lower() == "sap"
    await emit({
        "event": "pipeline_log",
        "agent": "codegen",
        "message": (
            f"SAP 4-agent pipeline | {display_name} | Dashboard → Data → RAG (step 2) → Integration."
            if sap_track
            else (
                f"Production pipeline started — json_app track | target: {display_name} | "
                "PRD → theme → AppDefinition → template → build verify."
            )
        ),
    })
    await emit({
        "event": "generation_start",
        "message": f"Generating production UI for {display_name}…",
    })

    blueprint = merged_plan.get("blueprint") if isinstance(merged_plan.get("blueprint"), dict) else {}
    selected_domain = str(blueprint.get("selected_domain") or blueprint.get("domain") or "").lower()
    from app_builder.services.sap_similar_tickets import wants_sap_similar_tickets

    source_upload = merged_plan.get("source_upload") if isinstance(merged_plan.get("source_upload"), dict) else {}
    has_user_upload = bool(source_upload.get("rows"))
    if selected_domain in ("support", "general", "others") or has_user_upload:
        is_sap = False
    else:
        is_sap = selected_domain == "sap" or wants_sap_similar_tickets(prd_text, requirement)

    others = selected_domain in {"others", "other", "general"}
    docs_task = None
    # Documents are optional. Missing ones are created in the background after the
    # user asks for the build, including for Others. Nothing is created before that.
    review_app = False
    if others:
        from app_builder.services.dynamic_template_agent import is_review_request

        # The end user brings the document, so an invented dataset or policy does not belong here.
        review_app = is_review_request(requirement)
    if not is_sap and not review_app:
        from app_builder.services.missing_build_docs import create_missing_build_docs

        docs_task = asyncio.create_task(create_missing_build_docs(
            merged_plan,
            requirement=requirement,
            domain=selected_domain,
            emit=emit,
            user_email=user_email,
            model_name=model_name,
            use_llm=use_llm,
        ))

    if is_sap:
        from app_builder.services.sap_json_app_codegen_pipeline import (
            run_sap_dashboard_phase,
            run_sap_data_definition_phase,
            run_sap_integration_phase,
            run_sap_rag_phase_pending,
        )

        screens = await run_sap_dashboard_phase(
            emit, app_name=display_name, requirement=requirement, plan_json=merged_plan
        )
    else:
        screens = await run_planner_phase(
            emit,
            app_name=display_name,
            requirement=requirement,
            prd_text=prd_text,
            uiux_text=uiux_text,
            plan_json=merged_plan,
        )
        await run_styling_phase(emit, plan_json=merged_plan, app_name=display_name)

    if not is_sap:
        try:
            from app_builder.services.kpi_agents import (
                derive_agent_specs,
                is_ecommerce_storefront_prompt,
                planned_event,
            )

            early_specs = (
                []
                if is_ecommerce_storefront_prompt(requirement, prd_text)
                else derive_agent_specs(None, requirement=requirement, prd=prd_text)
            )
            if early_specs:
                await emit(planned_event(early_specs))
        except Exception as exc:  # never block the build on the early preview
            logger.warning("[json_app] early agents preview skipped: %s", exc)

    agent_def = "sap_data_definition_agent" if is_sap else "app_definition_agent"

    async def _on_def_progress(msg: str) -> None:
        await emit({"event": "agent_progress", "agent": agent_def, "message": msg})

    async def _resolve() -> AppDefinition:
        if others:
            from app_builder.services.dynamic_template_agent import apply_dynamic_template, build_dynamic_template

            llm = None
            if use_llm:
                try:
                    from llm_helper import get_llm_for_user

                    llm = get_llm_for_user(user_email=user_email, model_name=model_name, temperature=0.2, streaming=False)
                except Exception as exc:
                    logger.warning("[json_app] template model unavailable: %s", exc)
            template = await build_dynamic_template(requirement, llm=llm, use_llm=use_llm and llm is not None)
            merged_plan["dynamic_template"] = template
            shell = {
                "meta": {"appName": template.get("appName") or "Workspace", "domain": "others"},
                "navigation": [{"label": "Home", "path": "/", "pageId": "home"}],
                "pages": [{"id": "home", "title": "Home", "blocks": []}],
                "mock": {},
            }
            return AppDefinition.model_validate(apply_dynamic_template(shell, template, requirement))
        defn = await resolve_app_definition(
            requirement=requirement,
            prd=prd_text,
            uiux=uiux_text,
            plan_json=merged_plan,
            app_name=app_name,
            use_llm=use_llm,
            on_progress=_on_def_progress,
        )
        if is_sap:
            defn.meta = defn.meta.model_copy(update={"domain": "sap", "sapRagPhase": "dashboard"})
        return defn

    if is_sap:
        definition = await run_sap_data_definition_phase(emit, screens=screens, resolve_coro=_resolve)
        await run_sap_rag_phase_pending(emit)
    else:
        definition = await run_app_definition_phase(
            emit,
            screens=screens,
            resolve_coro=_resolve,
        )

    if docs_task is not None:
        try:
            created_plan = await docs_task
            if created_plan.get("source_upload"):
                merged_plan["source_upload"] = created_plan["source_upload"]
            if created_plan.get("rag_upload"):
                merged_plan["rag_upload"] = created_plan["rag_upload"]
            if isinstance(plan_json, dict):
                if merged_plan.get("source_upload"):
                    plan_json["source_upload"] = merged_plan["source_upload"]
                if merged_plan.get("rag_upload"):
                    plan_json["rag_upload"] = merged_plan["rag_upload"]
        except Exception as exc:
            logger.warning("[json_app] missing dataset or RAG document was not created: %s", exc)

    if others:
        from app_builder.services.dynamic_template_agent import (
            TEMPLATE_AGENT,
            apply_dynamic_template,
            build_dynamic_template,
        )

        await emit({
            "event": "agent_start",
            "agent": TEMPLATE_AGENT,
            "message": "Creating a template from your request.",
        })
        template = merged_plan.get("dynamic_template") if isinstance(merged_plan.get("dynamic_template"), dict) else None
        if not template or not template.get("pages"):
            llm = None
            if use_llm:
                try:
                    from llm_helper import get_llm_for_user

                    llm = get_llm_for_user(user_email=user_email, model_name=model_name, temperature=0.2, streaming=False)
                except Exception as exc:
                    logger.warning("[json_app] template model unavailable: %s", exc)
            template = await build_dynamic_template(requirement, llm=llm, use_llm=use_llm and llm is not None)
        merged_plan["dynamic_template"] = template
        if isinstance(plan_json, dict):
            plan_json["dynamic_template"] = template
        definition = AppDefinition.model_validate(
            apply_dynamic_template(definition.model_dump(mode="json"), template, requirement)
        )
        await emit({
            "event": "agent_complete",
            "agent": TEMPLATE_AGENT,
            "message": f"{template.get('appName')} template applied: "
            + ", ".join(page.get("title") or "" for page in template.get("pages") or []),
        })

    upload = merged_plan.get("source_upload") if isinstance(merged_plan, dict) else None
    if others and isinstance(upload, dict) and upload.get("rows") and not upload.get("generated"):
        try:
            from app_builder.services.dynamic_template_agent import apply_others_user_rows

            template = merged_plan.get("dynamic_template") if isinstance(merged_plan.get("dynamic_template"), dict) else {}
            definition = AppDefinition.model_validate(
                apply_others_user_rows(definition.model_dump(mode="json"), template, upload, requirement)
            )
        except Exception as exc:
            logger.warning("[json_app] Others upload was not applied: %s", exc)
    elif not others and isinstance(upload, dict) and upload.get("rows"):
        try:
            from app_builder.services.operational_metrics_compute import (
                apply_source_data_pipeline,
                definition_with_synced_mock,
                uniquify_block_data_keys,
            )
            from app_builder.services.prompt_source_upload import apply_uploaded_source

            dumped = apply_uploaded_source(
                definition.model_dump(mode="json"),
                upload,
                requirement=requirement,
                prd=prd_text or "",
            )
            dumped = apply_source_data_pipeline(
                dumped,
                requirement=requirement,
                prd=prd_text or "",
                seed_if_empty=False,
                recompute_from_source=True,
            )
            definition = AppDefinition.model_validate(
                definition_with_synced_mock(uniquify_block_data_keys(dumped))
            )
        except Exception as exc:
            logger.warning("[json_app] uploaded source was not applied: %s", exc)

    rag_upload = merged_plan.get("rag_upload") if isinstance(merged_plan, dict) else None
    if isinstance(rag_upload, dict) and str(rag_upload.get("text") or "").strip():
        try:
            from app_builder.services.operational_metrics_compute import (
                definition_with_synced_mock,
                uniquify_block_data_keys,
            )

            dumped = definition.model_dump(mode="json")
            if others:
                from app_builder.services.dynamic_template_agent import attach_others_knowledge

                dumped = attach_others_knowledge(dumped, rag_upload)
            else:
                from app_builder.services.prompt_rag_upload import apply_rag_upload_to_definition

                dumped = apply_rag_upload_to_definition(dumped, rag_upload)
            definition = AppDefinition.model_validate(
                definition_with_synced_mock(uniquify_block_data_keys(dumped))
            )
        except Exception as exc:
            logger.warning("[json_app] uploaded RAG document was not applied: %s", exc)

    if not is_sap and not others:
        try:
            from app_builder.services.kpi_agents import run_kpi_agents_phase
            from app_builder.services.operational_metrics_compute import (
                definition_with_synced_mock,
                uniquify_block_data_keys,
            )

            with_agents = await run_kpi_agents_phase(
                definition.model_dump(mode="json"),
                emit,
                requirement=requirement,
                prd=prd_text or "",
            )
            definition = AppDefinition.model_validate(
                definition_with_synced_mock(uniquify_block_data_keys(with_agents))
            )
        except Exception as exc:
            logger.warning("[json_app] KPI agents phase skipped: %s", exc, exc_info=True)

    await emit({
        "event": "app_definition_json",
        "data": definition.to_json_dict(),
    })

    files = generate_json_app_files(
        requirement=requirement,
        prd=prd_text,
        uiux=uiux_text,
        plan_json=merged_plan,
        app_definition=definition,
        architecture=architecture,
        design_tokens=design_tokens,
        app_name=app_name,
    )

    data_blob = files.get("frontend/src/mock/data.json") or ""
    data_kb = len(data_blob.encode("utf-8")) / 1024.0

    if is_sap:
        await run_sap_integration_phase(
            emit,
            definition=definition,
            file_count=len(files),
            data_json_kb=data_kb,
        )
    else:
        await run_coding_phase(
            emit,
            definition=definition,
            file_count=len(files),
            data_json_kb=data_kb,
        )
        await run_integration_phase(emit, definition=definition, template_name=TEMPLATE_NAME)
        await run_validator_handoff(emit)

    return files
