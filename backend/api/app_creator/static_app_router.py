"""
Serve built frontends for generated apps at /app/{project_id}.
SPA fallback: unknown paths return index.html.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, Response

from app_builder.services.runtime_paths import resolve_project_root

logger = logging.getLogger("app_builder")

router = APIRouter(prefix="/app", tags=["App Static"])


def _resolve_static_dir(project_id: str) -> Optional[str]:
    """Resolve directory containing built frontend (dist/ or build/)."""
    project_root = resolve_project_root(project_id)
    if not os.path.isdir(project_root):
        return None
    # Check frontend/dist
    frontend_dist = os.path.join(project_root, "frontend", "dist")
    if os.path.isdir(frontend_dist):
        return frontend_dist
    # Check frontend/client/dist
    client_dist = os.path.join(project_root, "frontend", "client", "dist")
    if os.path.isdir(client_dist):
        return client_dist
    # Check frontend/client/build (CRA nested client)
    client_build = os.path.join(project_root, "frontend", "client", "build")
    if os.path.isdir(client_build):
        return client_build
    # Check root dist (single frontend app)
    root_dist = os.path.join(project_root, "dist")
    if os.path.isdir(root_dist):
        return root_dist
    # CRA uses build/
    frontend_build = os.path.join(project_root, "frontend", "build")
    if os.path.isdir(frontend_build):
        return frontend_build
    root_build = os.path.join(project_root, "build")
    if os.path.isdir(root_build):
        return root_build
    return None


def _inject_preview_auth(html_content: str, access_token: Optional[str], project_id: Optional[str] = None) -> str:
    """Inject JWT and API base for preview iframe."""
    scripts = []
    if project_id:
        api_base = f"/api/apps/{project_id}"
        app_base = f"/app/{project_id}"
        scripts.append(f"window.__AKKIO_API_BASE__ = {json.dumps(api_base)};")
        scripts.append(f"window.__AKKIO_BASE_PATH__ = {json.dumps(app_base)};")
    if access_token and access_token.strip():
        token_js = json.dumps(access_token.strip())
        scripts.append(f"window.__AKKIO_ACCESS_TOKEN__ = {token_js};")
        scripts.append("""(function() {
  var token = window.__AKKIO_ACCESS_TOKEN__;
  if (!token || !window.fetch) return;
  var orig = window.fetch.bind(window);
  window.fetch = function(url, opts) {
    opts = opts || {};
    var headers = new Headers(opts.headers || {});
    if (!headers.has('Authorization')) headers.set('Authorization', 'Bearer ' + token);
    opts.headers = headers;
    return orig(url, opts);
  };
})();""")
    if not scripts:
        return html_content
    script = "<script>\n" + "\n".join(scripts) + "\n</script>"
    if "</head>" in html_content:
        return html_content.replace("</head>", script + "</head>", 1)
    return script + html_content


def _serve_index(static_dir: str, access_token: Optional[str] = None, project_id: Optional[str] = None):
    index_path = os.path.join(static_dir, "index.html")
    if not os.path.isfile(index_path):
        raise HTTPException(status_code=404, detail="index.html not found")
    # Always inject API base (and token when present) so preview works like hosted SaaS.
    if project_id or access_token:
        with open(index_path, "r", encoding="utf-8", errors="replace") as f:
            body = _inject_preview_auth(f.read(), access_token, project_id)
        return HTMLResponse(content=body)
    # Always inject API base for hosted preview (same-origin /api/apps/{id})
    with open(index_path, "r", encoding="utf-8", errors="replace") as f:
        body = _inject_preview_auth(f.read(), access_token, project_id)
    return HTMLResponse(content=body)


def _guess_media_type(path: str) -> str:
    lower = path.lower()
    if lower.endswith(".js"):
        return "application/javascript"
    if lower.endswith(".css"):
        return "text/css"
    if lower.endswith(".json"):
        return "application/json"
    if lower.endswith(".svg"):
        return "image/svg+xml"
    if lower.endswith(".woff2"):
        return "font/woff2"
    return "application/octet-stream"


def _serve_static_file(full_path: str) -> Response:
    """Serve bytes with explicit Content-Length (avoids ERR_CONTENT_LENGTH_MISMATCH on some hosts)."""
    expected = os.path.getsize(full_path)
    body = b""
    for attempt in range(3):
        with open(full_path, "rb") as f:
            body = f.read()
        if len(body) == expected:
            break
        logger.warning(
            "[static_app] size mismatch for %s (disk=%s read=%s attempt=%s)",
            full_path,
            expected,
            len(body),
            attempt + 1,
        )
        expected = os.path.getsize(full_path)
    if len(body) != expected:
        raise HTTPException(
            status_code=503,
            detail="Asset still being written; retry in a few seconds.",
        )
    # Short cache for JS/CSS so a truncated download is not sticky for an hour.
    lower = full_path.lower()
    cache = "public, max-age=120" if lower.endswith((".js", ".css")) else "public, max-age=3600"
    return Response(
        content=body,
        media_type=_guess_media_type(full_path),
        headers={
            "Content-Length": str(len(body)),
            "Cache-Control": cache,
            "Accept-Ranges": "none",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get("/{project_id}")
@router.get("/{project_id}/")
async def serve_app_root(project_id: str, access_token: Optional[str] = Query(None)):
    """Serve index.html for /app/{project_id}."""
    static_dir = _resolve_static_dir(project_id)
    if not static_dir:
        raise HTTPException(status_code=404, detail="App not found or not built. Run build first.")
    return _serve_index(static_dir, access_token, project_id)


@router.get("/{project_id}/{path:path}")
async def serve_app_path(
    project_id: str,
    path: str,
    access_token: Optional[str] = Query(None),
):
    """Serve static file or index.html for SPA routing."""
    static_dir = _resolve_static_dir(project_id)
    if not static_dir:
        raise HTTPException(status_code=404, detail="App not found or not built")
    full_path = os.path.normpath(os.path.join(static_dir, path))
    if not full_path.startswith(os.path.abspath(static_dir)):
        raise HTTPException(status_code=400, detail="Invalid path")
    if os.path.isfile(full_path):
        return _serve_static_file(full_path)
    # SPA fallback
    return _serve_index(static_dir, access_token, project_id)
