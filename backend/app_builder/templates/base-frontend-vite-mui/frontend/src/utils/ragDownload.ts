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

/** Map common unicode to WinAnsi-safe Latin-1 for Helvetica in PDF. */
function toPdfLatin1(s: string): string {
  return Array.from(s)
    .map((ch) => {
      const code = ch.charCodeAt(0);
      if (code === 0x20ac) return 'EUR'; // €
      if (code === 0x20b9) return 'INR'; // ₹
      if (code === 0x2013 || code === 0x2014) return '-';
      if (code === 0x2018 || code === 0x2019) return "'";
      if (code === 0x201c || code === 0x201d) return '"';
      if (code === 0x2026) return '...';
      if (code <= 0xff) return ch;
      return '?';
    })
    .join('');
}

function escapePdfString(s: string): string {
  return toPdfLatin1(s)
    .replace(/\\/g, '\\\\')
    .replace(/\(/g, '\\(')
    .replace(/\)/g, '\\)');
}

function wrapLines(text: string, maxChars: number): string[] {
  const out: string[] = [];
  for (const raw of text.replace(/\r\n/g, '\n').split('\n')) {
    const line = raw.length ? raw : ' ';
    if (line.length <= maxChars) {
      out.push(line);
      continue;
    }
    let rest = line;
    while (rest.length > maxChars) {
      let cut = rest.lastIndexOf(' ', maxChars);
      if (cut < Math.floor(maxChars * 0.5)) cut = maxChars;
      out.push(rest.slice(0, cut));
      rest = rest.slice(cut).replace(/^\s+/, '');
    }
    if (rest) out.push(rest);
  }
  return out.length ? out : [' '];
}

/** Minimal multi-page text PDF (Helvetica) — no external PDF library. */
function buildTextPdf(title: string, body: string): Blob {
  const pageWidth = 612; // US Letter
  const pageHeight = 792;
  const margin = 54;
  const fontSize = 10;
  const titleSize = 14;
  const lineHeight = 14;
  const maxChars = 90;
  const usableHeight = pageHeight - margin * 2 - titleSize - 24;
  const linesPerPage = Math.max(1, Math.floor(usableHeight / lineHeight));

  const allLines = wrapLines(body, maxChars);
  const pages: string[][] = [];
  for (let i = 0; i < allLines.length; i += linesPerPage) {
    pages.push(allLines.slice(i, i + linesPerPage));
  }
  if (!pages.length) pages.push([' ']);

  const objects: string[] = [];
  const offsets: number[] = [0];

  const addObject = (content: string) => {
    offsets.push(0); // filled after join
    objects.push(content);
    return objects.length;
  };

  // 1: Catalog
  addObject('<< /Type /Catalog /Pages 2 0 R >>');
  // 2: Pages (kids filled later)
  const pagesObjIndex = addObject(''); // placeholder
  // 3: Font
  addObject('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>');

  const pageObjIds: number[] = [];
  const contentObjIds: number[] = [];

  pages.forEach((pageLines, pageIdx) => {
    const contentId = objects.length + 2; // page then content
    const pageId = objects.length + 1;
    pageObjIds.push(pageId);
    contentObjIds.push(contentId);

    const streamLines: string[] = [
      'BT',
      `/F1 ${titleSize} Tf`,
      `${margin} ${pageHeight - margin - titleSize} Td`,
      `(${escapePdfString(pageIdx === 0 ? title : `${title} (cont.)`)}) Tj`,
      `/F1 ${fontSize} Tf`,
      `0 -${titleSize + 10} Td`,
    ];
    pageLines.forEach((line, i) => {
      if (i > 0) streamLines.push(`0 -${lineHeight} Td`);
      streamLines.push(`(${escapePdfString(line)}) Tj`);
    });
    streamLines.push('ET');
    const stream = streamLines.join('\n');
    addObject(
      `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${pageWidth} ${pageHeight}] ` +
        `/Contents ${contentId} 0 R /Resources << /Font << /F1 3 0 R >> >> >>`,
    );
    addObject(`<< /Length ${stream.length} >>\nstream\n${stream}\nendstream`);
  });

  objects[pagesObjIndex - 1] =
    `<< /Type /Pages /Kids [${pageObjIds.map((id) => `${id} 0 R`).join(' ')}] /Count ${pageObjIds.length} >>`;

  let pdf = '%PDF-1.4\n';
  const finalOffsets: number[] = [0];
  objects.forEach((obj, i) => {
    finalOffsets[i + 1] = pdf.length;
    pdf += `${i + 1} 0 obj\n${obj}\nendobj\n`;
  });
  const xrefPos = pdf.length;
  pdf += `xref\n0 ${objects.length + 1}\n`;
  pdf += '0000000000 65535 f \n';
  for (let i = 1; i <= objects.length; i++) {
    pdf += `${String(finalOffsets[i]).padStart(10, '0')} 00000 n \n`;
  }
  pdf += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\n`;
  pdf += `startxref\n${xrefPos}\n%%EOF`;

  // Binary-safe: encode as latin1 bytes
  const bytes = new Uint8Array(pdf.length);
  for (let i = 0; i < pdf.length; i++) bytes[i] = pdf.charCodeAt(i) & 0xff;
  return new Blob([bytes], { type: 'application/pdf' });
}

export async function downloadRagDataPdf(
  definition: AppDefinition,
  pageId?: string,
): Promise<void> {
  const apiBase = getAkkioApiBase();
  if (!apiBase) {
    throw new Error('Open this app from the Akkio host (/app/...) to export RAG data.');
  }
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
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
  const data = (await res.json()) as { context?: string; appName?: string; detail?: unknown };
  if (!res.ok) {
    const detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
    throw new Error(detail || 'Export failed');
  }
  const appName = data.appName || definition.meta?.appName || 'App';
  const context = data.context || '';
  const title = `RAG data export — ${appName}`;
  const blob = buildTextPdf(title, context);
  const safeName = String(appName).replace(/[^\w.-]+/g, '-').replace(/-+/g, '-').slice(0, 60) || 'app';
  const url = URL.createObjectURL(blob);
  try {
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `${safeName}-rag-data.pdf`;
    anchor.rel = 'noopener';
    anchor.style.display = 'none';
    document.body.appendChild(anchor);
    anchor.click();
    document.body.removeChild(anchor);
  } finally {
    URL.revokeObjectURL(url);
  }
}
