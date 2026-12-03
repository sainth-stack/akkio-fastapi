const MAX_ROWS = 2000;

function splitLine(line, delim) {
  if (delim !== ',') return line.split(delim).map((cell) => cell.trim());
  const cells = [];
  let current = '';
  let quoted = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (ch === '"') {
      if (quoted && line[i + 1] === '"') {
        current += '"';
        i += 1;
      } else {
        quoted = !quoted;
      }
    } else if (ch === ',' && !quoted) {
      cells.push(current.trim());
      current = '';
    } else {
      current += ch;
    }
  }
  cells.push(current.trim());
  return cells;
}

function coerce(value) {
  const text = String(value ?? '').trim();
  if (!text) return '';
  const numeric = text.replace(/,/g, '');
  if (/^-?\d+$/.test(numeric)) return Number(numeric);
  if (/^-?\d+\.\d+$/.test(numeric)) return Number(numeric);
  return text;
}

function headersLookLikeDataColumns(columns) {
  const cleaned = columns.map((c) => String(c || '').trim()).filter(Boolean);
  if (cleaned.length < 3) return false;
  let ok = 0;
  for (const h of cleaned) {
    if (h.length > 64 || /[()[\]{}]/.test(h)) return false;
    if (h.includes(' ') && !h.includes('_')) return false;
    const slug = h.toLowerCase().replace(/[^a-z0-9_]+/g, '_').replace(/^_|_$/g, '');
    if (/^[a-z][a-z0-9_]{1,48}$/.test(slug)) ok += 1;
  }
  return ok >= 3;
}

/** Header row plus data rows. Returns null when the text is not a table. */
export function parseDelimited(text) {
  const lines = String(text || '')
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  if (lines.length < 2) return null;
  const delim = lines[0].includes('\t') ? '\t' : ',';
  const columns = splitLine(lines[0], delim).filter(Boolean);
  if (columns.length < 1) return null;
  const rows = [];
  for (const line of lines.slice(1)) {
    const cells = splitLine(line, delim);
    if (cells.filter(Boolean).length < 1) continue;
    const row = {};
    columns.forEach((header, index) => {
      row[header] = coerce(cells[index] ?? '');
    });
    rows.push(row);
    if (rows.length >= MAX_ROWS) break;
  }
  if (!rows.length) return null;
  return { columns, rows };
}

/**
 * A prompt may include a pasted CSV/TSV block. The lines before the table stay
 * the requirement; the table becomes the uploaded dataset.
 * Requires a real header (3 or more columns) so a normal sentence with commas
 * is left as the prompt.
 */
export function splitPromptAndTable(text) {
  const lines = String(text || '').split(/\r?\n/);
  for (let i = 0; i < lines.length - 1; i += 1) {
    const useTabs = lines[i].includes('\t') && lines[i + 1].includes('\t');
    const delim = useTabs ? '\t' : ',';
    const headers = splitLine(lines[i], delim).filter(Boolean);
    const headerCells = headers.length;
    const nextCells = splitLine(lines[i + 1], delim).filter(Boolean).length;
    if (headerCells < 3 || Math.abs(headerCells - nextCells) > 1) continue;
    if (!useTabs && !headersLookLikeDataColumns(headers)) continue;
    const table = parseDelimited(lines.slice(i).join('\n'));
    if (!table || table.columns.length < 3) continue;
    return { prompt: lines.slice(0, i).join('\n').trim(), table };
  }
  return { prompt: String(text || '').trim(), table: null };
}
