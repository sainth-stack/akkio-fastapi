import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react';
import definitionJson from '../mock/data.json';
import { getAkkioAccessToken, getAkkioApiBase } from './akkioApi';
import {
  applyRowsToDefinition,
  loadStoredRows,
  nextRecordId,
  recordModelOf,
  saveStoredRows,
} from './localRecords';

export interface AppDefinition {
  version: number;
    meta: {
    appName: string;
    description: string;
    domain: string;
    capabilities?: string[];
    agents?: Array<{
      id: string;
      order: number;
      name: string;
      badge: string;
      pageId: string;
      path: string;
      objective?: string;
      named?: boolean;
      findingKind?: string;
      summary?: string;
      kpi?: { label: string; valueKey: string };
      measure?: string;
      dimensions?: string[];
    }>;
    dataSource?: string;
    dataModel?: string;
    sourceDatasets?: Array<{
      id: string;
      dataKey: string;
      title: string;
      description?: string;
      columns: Array<{ field: string; header: string; type?: string }>;
    }>;
    authModel?: Record<string, unknown>;
    reviewModel?: Record<string, unknown>;
    recordModel?: Record<string, unknown>;
    predictConfig?: {
      targetField?: string;
      fields?: Array<{ key: string; label?: string; unit?: string }>;
      baseline?: Record<string, number>;
      description?: string;
    };
  };
  theme: Record<string, unknown>;
  navigation: Array<{
    label: string;
    path: string;
    icon: string;
    pageId: string;
    group?: string;
    badge?: string;
  }>;
  pages: Array<{
    id: string;
    title: string;
    subtitle?: string;
    kind?: string;
    agentId?: string;
    blocks: Array<Record<string, unknown>>;
  }>;
  data?: Record<string, unknown>;
  mock?: Record<string, unknown>;
}

export type ImportTarget = {
  dataKey: string;
  blockType: string;
  pageId: string;
  label: string;
};

type AppDefinitionContextValue = {
  definition: AppDefinition | null;
  loading: boolean;
  error: string | null;
  /** Replace UI state from server (e.g. after data upload). Does not call /definition. */
  applyDefinition: (next: AppDefinition) => void;
  /** Optional: fetch latest from GET /definition (off by default on app load). */
  refreshDefinition: () => Promise<void>;
  importTargets: ImportTarget[];
  createRecord: (values: Record<string, unknown>) => void;
  setRecordStatus: (recordId: string, status: string) => void;
};

const AppDefinitionContext = createContext<AppDefinitionContextValue | null>(null);

function collectImportTargets(defn: AppDefinition): ImportTarget[] {
  const fromMeta = defn.meta?.sourceDatasets;
  if (Array.isArray(fromMeta) && fromMeta.length) {
    return fromMeta.map((ds) => ({
      dataKey: ds.dataKey,
      blockType: 'sourceTable',
      pageId: '',
      label: ds.title || ds.id || ds.dataKey,
    }));
  }
  const targets: ImportTarget[] = [];
  const seen = new Set<string>();
  for (const page of defn.pages || []) {
    for (const block of page.blocks || []) {
      const dk = String(block.dataKey || '');
      if (!dk || seen.has(dk) || dk.startsWith('source_')) continue;
      seen.add(dk);
      targets.push({
        dataKey: dk,
        blockType: String(block.type || ''),
        pageId: page.id,
        label: String(block.title || block.type || dk),
      });
    }
  }
  return targets;
}

function withStoredRecords(definition: AppDefinition): AppDefinition {
  const stored = loadStoredRows(definition);
  return stored ? applyRowsToDefinition(definition, stored) : definition;
}

export function AppDefinitionProvider({ children }: { children: ReactNode }) {
  const staticDef = definitionJson as AppDefinition;
  const [definition, setDefinition] = useState<AppDefinition>(() => withStoredRecords(staticDef));
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const applyDefinition = useCallback((next: AppDefinition) => {
    setDefinition(next);
    setError(null);
  }, []);

  const createRecord = useCallback((values: Record<string, unknown>) => {
    setDefinition((prev) => {
      const model = recordModelOf(prev);
      if (!model) return prev;
      const current = ((prev.data || prev.mock || {})[model.dataKey] as Array<Record<string, unknown>>) || [];
      const row: Record<string, unknown> = {};
      for (const column of model.columns) row[column] = values[column] ?? '';
      row[model.idField] = values[model.idField] || nextRecordId(current, model.idField);
      if (model.statusField && !row[model.statusField]) row[model.statusField] = 'Submitted';
      const rows = [row, ...current];
      const next = applyRowsToDefinition(prev, rows);
      saveStoredRows(next, rows);
      return next;
    });
  }, []);

  const setRecordStatus = useCallback((recordId: string, status: string) => {
    setDefinition((prev) => {
      const model = recordModelOf(prev);
      if (!model) return prev;
      const current = ((prev.data || prev.mock || {})[model.dataKey] as Array<Record<string, unknown>>) || [];
      const rows = current.map((row) => (
        String(row[model.idField]) === String(recordId) ? { ...row, [model.statusField || 'status']: status } : row
      ));
      const next = applyRowsToDefinition(prev, rows);
      saveStoredRows(next, rows);
      return next;
    });
  }, []);

  const recomputeFromSource = useCallback(async () => {
    const base = getAkkioApiBase();
    if (!base) return;
    const model = staticDef.meta?.dataModel || '';
    if (model !== 'source_compute_v1' || recordModelOf(staticDef)) return;
    setLoading(true);
    setError(null);
    try {
      const token = getAkkioAccessToken();
      const headers: Record<string, string> = { 'Content-Type': 'application/json' };
      if (token) headers.Authorization = `Bearer ${token}`;
      const res = await fetch(`${base}/data/compute`, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          messages: [],
          app_definition: staticDef,
        }),
      });
      const payload = (await res.json()) as {
        data?: AppDefinition['data'];
        pages?: AppDefinition['pages'];
        meta?: AppDefinition['meta'];
        detail?: unknown;
      };
      if (!res.ok) {
        throw new Error(String(payload.detail || 'Could not compute chart data'));
      }
      setDefinition((prev) => ({
        ...prev,
        data: payload.data ?? prev.data,
        pages: payload.pages ?? prev.pages,
        meta: { ...prev.meta, ...(payload.meta || {}) },
      }));
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to compute metrics');
      setDefinition(staticDef);
    } finally {
      setLoading(false);
    }
  }, [staticDef]);

  useEffect(() => {
    void recomputeFromSource();
  }, [recomputeFromSource]);

  const refreshDefinition = useCallback(async () => {
    const base = getAkkioApiBase();
    if (!base) {
      setDefinition(staticDef);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const token = getAkkioAccessToken();
      const headers: Record<string, string> = {};
      if (token) headers.Authorization = `Bearer ${token}`;
      const res = await fetch(`${base}/definition`, { headers });
      if (!res.ok) {
        if (res.status === 404) {
          setDefinition(staticDef);
          return;
        }
        throw new Error(`Could not load app data (${res.status})`);
      }
      const data = (await res.json()) as AppDefinition;
      setDefinition(withStoredRecords(data));
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to load definition');
      setDefinition(withStoredRecords(staticDef));
    } finally {
      setLoading(false);
    }
  }, [staticDef]);

  const importTargets = useMemo(
    () => (definition ? collectImportTargets(definition) : []),
    [definition],
  );

  const value = useMemo(
    () => ({
      definition,
      loading,
      error,
      applyDefinition,
      refreshDefinition,
      importTargets,
      createRecord,
      setRecordStatus,
    }),
    [definition, loading, error, applyDefinition, refreshDefinition, importTargets, createRecord, setRecordStatus],
  );

  return <AppDefinitionContext.Provider value={value}>{children}</AppDefinitionContext.Provider>;
}

export function useAppDefinition(): AppDefinitionContextValue {
  const ctx = useContext(AppDefinitionContext);
  if (!ctx) {
    const definition = definitionJson as AppDefinition;
    return {
      definition,
      loading: false,
      error: null,
      applyDefinition: () => {},
      refreshDefinition: async () => {},
      importTargets: collectImportTargets(definition),
      createRecord: () => {},
      setRecordStatus: () => {},
    };
  }
  return ctx;
}

export function dataBag(definition: AppDefinition): Record<string, unknown> {
  return definition.data || definition.mock || {};
}

export function getDataSlice(definition: AppDefinition, key: string): unknown {
  return dataBag(definition)[key];
}

/** @deprecated use getDataSlice */
export function getMockSlice(definition: AppDefinition, key: string): unknown {
  return getDataSlice(definition, key);
}
