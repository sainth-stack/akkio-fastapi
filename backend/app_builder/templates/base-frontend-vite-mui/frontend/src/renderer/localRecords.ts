import { appStorageScope } from './appStorage';
import type { AppDefinition } from './useAppDefinition';

export type RecordModel = {
  dataKey: string;
  approvalsKey: string;
  idField: string;
  statusField: string;
  columns: string[];
  createPageIds: string[];
  createLabel: string;
  seed: string;
  pages: Array<{ id: string; kpis?: string[]; charts?: string[] }>;
};

type StoredRecords = {
  seed: string;
  rows: Array<Record<string, unknown>>;
};

export function recordModelOf(definition: AppDefinition | null): RecordModel | null {
  const meta = definition?.meta as (AppDefinition['meta'] & { recordModel?: RecordModel }) | undefined;
  const model = meta?.recordModel;
  if (!model?.dataKey || !Array.isArray(model.columns) || !model.columns.length) return null;
  return model;
}

function storageKey(definition: AppDefinition): string {
  return `akkio-records:${appStorageScope()}:${definition.meta?.appName || 'app'}`;
}

export function loadStoredRows(definition: AppDefinition): Array<Record<string, unknown>> | null {
  const model = recordModelOf(definition);
  if (!model || typeof window === 'undefined') return null;
  try {
    const raw = window.localStorage.getItem(storageKey(definition));
    if (!raw) return null;
    const parsed = JSON.parse(raw) as StoredRecords;
    if (parsed.seed !== model.seed || !Array.isArray(parsed.rows)) return null;
    return parsed.rows;
  } catch {
    return null;
  }
}

export function saveStoredRows(definition: AppDefinition, rows: Array<Record<string, unknown>>): void {
  const model = recordModelOf(definition);
  if (!model || typeof window === 'undefined') return;
  const payload: StoredRecords = { seed: model.seed, rows };
  window.localStorage.setItem(storageKey(definition), JSON.stringify(payload));
}

function kpiValue(label: string, rows: Array<Record<string, unknown>>): string | number {
  const low = label.toLowerCase();
  const status = (row: Record<string, unknown>) => String(row.status || '').toLowerCase();
  if (low.includes('pending') || low.includes('submitted')) {
    return rows.filter((row) => ['submitted', 'draft', 'pending'].includes(status(row))).length;
  }
  if (low.includes('reject')) return rows.filter((row) => status(row).includes('reject')).length;
  if (low.includes('approv')) return rows.filter((row) => status(row).includes('approv')).length;
  if (low.includes('hour')) {
    const billableOnly = low.includes('billable');
    const total = rows.reduce((sum, row) => {
      if (billableOnly && row.billable_hours != null && row.billable_hours !== '') {
        return sum + (Number(row.billable_hours) || 0);
      }
      if (billableOnly && !['yes', 'true', '1'].includes(String(row.billable || '').toLowerCase())) return sum;
      return sum + (Number(row.hours ?? row.hours_worked) || 0);
    }, 0);
    return Math.round(total * 10) / 10;
  }
  if (/(cost|amount|expense|spend)/.test(low)) {
    const field = rows.some((row) => row.amount != null && row.amount !== '') ? 'amount' : 'estimated_cost';
    const total = rows.reduce((sum, row) => sum + (Number(row[field]) || 0), 0);
    return Math.round(total * 100) / 100;
  }
  if (low.includes('open')) {
    return rows.filter((row) => ['open', 'draft', 'submitted', 'in progress'].includes(status(row))).length;
  }
  return rows.length;
}

function chartRows(chart: string, rows: Array<Record<string, unknown>>, columns: string[]): Array<{ name: string; value: number }> {
  const low = chart.toLowerCase();
  let group = columns.includes('status') ? 'status' : columns[1] || columns[0];
  for (const candidate of ['project', 'category', 'destination', 'employee', 'traveler', 'owner', 'status']) {
    if (low.includes(candidate) && columns.includes(candidate)) {
      group = candidate;
      break;
    }
  }
  const valueField = columns.includes('hours')
    ? 'hours'
    : columns.includes('amount')
      ? 'amount'
      : columns.includes('estimated_cost')
        ? 'estimated_cost'
        : '';
  const totals = new Map<string, number>();
  for (const row of rows) {
    const name = String(row[group] || 'Other');
    const add = valueField ? Number(row[valueField]) || 0 : 1;
    totals.set(name, (totals.get(name) || 0) + add);
  }
  return [...totals.entries()].map(([name, value]) => ({ name, value: Math.round(value * 100) / 100 }));
}

export function applyRowsToDefinition(
  definition: AppDefinition,
  rows: Array<Record<string, unknown>>,
): AppDefinition {
  const model = recordModelOf(definition);
  if (!model) return definition;
  const data = { ...(definition.data || definition.mock || {}) };
  data[model.dataKey] = rows;
  const statusField = model.statusField;
  data[model.approvalsKey] = statusField
    ? rows.filter((row) => ['submitted', 'pending', 'draft'].includes(String(row[statusField] || '').toLowerCase()))
    : rows;

  for (const page of model.pages || []) {
    if (page.kpis?.length) {
      const values: Record<string, string | number> = {};
      page.kpis.forEach((label, index) => {
        values[`kpi_${index + 1}`] = kpiValue(label, rows);
      });
      data[`kpis_${page.id}`] = values;
    }
    (page.charts || []).forEach((chart, index) => {
      data[`chart_${page.id}_${index + 1}`] = chartRows(chart, rows, model.columns);
    });
  }

  return { ...definition, data, mock: { ...data } };
}

export function nextRecordId(rows: Array<Record<string, unknown>>, idField: string): string {
  const prefix = String(rows[0]?.[idField] || 'REC').replace(/\d+$/, '') || 'REC-';
  return `${prefix}${Date.now().toString().slice(-6)}`;
}
