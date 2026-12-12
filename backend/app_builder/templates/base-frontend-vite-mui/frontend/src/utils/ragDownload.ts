import type { AppDefinition } from '../renderer/useAppDefinition';
import { getAkkioAccessToken, getAkkioApiBase } from '../renderer/akkioApi';

export function buildAppDefinitionPayload(definition: AppDefinition) {
  return {
    meta: definition.meta,
    pages: definition.pages,
    data: definition.data || definition.mock,
    appKind: (definition as { appKind?: string }).appKind,
  };
}

export async function downloadRagDataPdf(
  definition: AppDefinition,
  pageId?: string,
): Promise<void> {
  const apiBase = getAkkioApiBase();
  if (!apiBase) {
    throw new Error('Open this app from the Akkio host (/app/...) to export RAG data.');
  }
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    Accept: 'application/pdf',
  };
  const token = getAkkioAccessToken();
  if (token) headers.Authorization = `Bearer ${token}`;

  const res = await fetch(`${apiBase}/chat/rag-export`, {
    method: 'POST',
    headers,
    body: JSON.stringify({
      messages: [{ role: 'user', content: 'export rag data' }],
      page_id: pageId,
      app_definition: buildAppDefinitionPayload(definition),
    }),
  });

  const contentType = (res.headers.get('Content-Type') || '').toLowerCase();
  if (!res.ok) {
    let detail = `Export failed (${res.status})`;
    try {
      if (contentType.includes('application/json')) {
        const data = (await res.json()) as { detail?: unknown };
        detail =
          typeof data.detail === 'string'
            ? data.detail
            : data.detail
              ? JSON.stringify(data.detail)
              : detail;
      } else {
        detail = (await res.text()) || detail;
      }
    } catch {
      /* keep default */
    }
    throw new Error(detail);
  }

  if (!contentType.includes('application/pdf')) {
    throw new Error('Server did not return a PDF. Regenerate or re-open the app and try again.');
  }

  const blob = await res.blob();
  if (!blob.size) {
    throw new Error('PDF export was empty.');
  }

  const appName = definition.meta?.appName || 'App';
  const safeName =
    String(appName)
      .replace(/[^\w.-]+/g, '-')
      .replace(/-+/g, '-')
      .slice(0, 60) || 'app';
  const dispo = res.headers.get('Content-Disposition') || '';
  const match = /filename="?([^";]+)"?/i.exec(dispo);
  const filename = match?.[1] || `${safeName}-rag-data.pdf`;

  const url = URL.createObjectURL(blob);
  try {
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = filename.endsWith('.pdf') ? filename : `${filename}.pdf`;
    anchor.rel = 'noopener';
    anchor.style.display = 'none';
    document.body.appendChild(anchor);
    anchor.click();
    document.body.removeChild(anchor);
  } finally {
    URL.revokeObjectURL(url);
  }
}
