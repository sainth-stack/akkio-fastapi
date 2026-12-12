import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Box,
  Button,
  Card,
  CardContent,
  FormControl,
  Grid,
  InputLabel,
  LinearProgress,
  MenuItem,
  Select,
  CircularProgress,
  Stack,
  TextField,
  Typography,
} from '@mui/material';
import TrendingUpIcon from '@mui/icons-material/TrendingUp';
import SyncIcon from '@mui/icons-material/Sync';
import { useAppDefinition, type AppDefinition } from '../renderer/useAppDefinition';
import { buildAppDefinitionPayload } from '../utils/ragDownload';
import { getAkkioAccessToken, getAkkioApiBase } from '../renderer/akkioApi';
import PredictionIndicators, { type LivePrediction } from '../components/predict/PredictionIndicators';

type PredictField = {
  key: string;
  label: string;
  unit?: string;
  inputType?: 'number' | 'text' | 'select';
  options?: string[];
};
type PredictConfig = {
  targetField?: string;
  fields?: PredictField[];
  baseline?: Record<string, string | number>;
  description?: string;
};

function fieldLabel(f: PredictField): string {
  const { label, unit } = f;
  if (!unit || f.inputType !== 'number') return label;
  const low = label.toLowerCase();
  if (low.includes(`(${unit})`) || low.includes(unit)) return label;
  return `${label} (${unit})`;
}

const MIN_PREDICT_UI_MS = 800;

function fieldsFromDefinition(definition: AppDefinition | null): PredictField[] {
  const aggregateKey = /^(avg_|average_|total_primary_|total_records|high_risk_count)/i;

  // Prefer uploaded sheet columns — all of them, matching Excel / table order.
  const sheetFields: PredictField[] = [];
  const sheetSeen = new Set<string>();
  const datasets = (
    definition?.meta as {
      sourceDatasets?: Array<{
        columns?: Array<{ field?: string; header?: string; type?: string }>;
      }>;
    } | undefined
  )?.sourceDatasets;
  for (const ds of datasets || []) {
    for (const col of ds.columns || []) {
      const key = String(col.field || '');
      const label = String(col.header || key.replace(/_/g, ' '));
      const ctype = String(col.type || '');
      if (!key || sheetSeen.has(key) || aggregateKey.test(key)) continue;
      sheetSeen.add(key);
      const numeric = ctype === 'number' || ctype === 'datetime';
      sheetFields.push({
        key,
        label,
        inputType: numeric ? 'number' : 'select',
      });
    }
  }

  const configured = definition?.meta?.predictConfig?.fields;
  if (configured?.length) {
    const byKey = new Map(
      configured
        .filter((f) => f.key && !aggregateKey.test(f.key))
        .map((f) => [
          f.key,
          {
            key: f.key,
            label: f.label || f.key.replace(/_/g, ' '),
            unit: f.unit,
            inputType: (f as PredictField).inputType || 'number',
            options: (f as PredictField).options,
          } as PredictField,
        ]),
    );
    if (sheetFields.length) {
      return sheetFields.map((sf) => {
        const cfg = byKey.get(sf.key);
        return cfg
          ? { ...sf, ...cfg, label: cfg.label || sf.label }
          : sf;
      });
    }
    return Array.from(byKey.values());
  }

  if (sheetFields.length) return sheetFields;

  const fields: PredictField[] = [];
  const seen = new Set<string>();
  for (const page of definition?.pages || []) {
    for (const block of page.blocks || []) {
      if (String(block.type || '') !== 'dataTable') continue;
      const columns = Array.isArray(block.columns) ? block.columns : [];
      for (const col of columns) {
        if (!col || typeof col !== 'object') continue;
        const row = col as { field?: string; header?: string; type?: string };
        const key = String(row.field || '');
        const label = String(row.header || key);
        if (!key || seen.has(key) || aggregateKey.test(key)) continue;
        seen.add(key);
        fields.push({
          key,
          label,
          inputType: row.type === 'number' ? 'number' : 'select',
        });
      }
    }
  }
  return fields;
}

function baselineToForm(
  fields: PredictField[],
  baseline: Record<string, string | number>,
): Record<string, string> {
  const out: Record<string, string> = {};
  fields.forEach(({ key }) => {
    out[key] = baseline[key] != null && baseline[key] !== '' ? String(baseline[key]) : '';
  });
  return out;
}

export default function PredictPage() {
  const { definition } = useAppDefinition();
  const apiBase = getAkkioApiBase();
  const predictConfig = (definition?.meta?.predictConfig as PredictConfig | undefined) ?? undefined;

  const fields = useMemo<PredictField[]>(() => fieldsFromDefinition(definition), [definition]);

  const [targetField, setTargetField] = useState('');
  const [values, setValues] = useState<Record<string, string>>({});
  const [scenario, setScenario] = useState('');
  const [loading, setLoading] = useState(false);
  const [syncing, setSyncing] = useState(false);
  const [result, setResult] = useState<LivePrediction | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [baselineLoaded, setBaselineLoaded] = useState(false);

  useEffect(() => {
    const initialTarget = predictConfig?.targetField || fields[0]?.key || '';
    setTargetField(initialTarget);
    const stored = predictConfig?.baseline || {};
    const hasBaseline = Object.values(stored).some((v) => v != null && v !== '' && Number(v) !== 0);
    const hasTextBaseline = Object.values(stored).some((v) => typeof v === 'string' && v !== '');
    if (hasBaseline || hasTextBaseline || Object.keys(stored).length > 0) {
      setValues(baselineToForm(fields, stored));
      setBaselineLoaded(true);
    }
  }, [fields, predictConfig?.baseline, predictConfig?.targetField]);

  const inputFields = useMemo(
    () => fields.filter((f) => f.key !== targetField),
    [fields, targetField],
  );

  const postPredict = useCallback(
    async (body: Record<string, unknown>) => {
      if (!apiBase) throw new Error('Open this app from the Akkio host to run predictions.');
      if (!definition) throw new Error('App definition is not loaded.');
      const headers: Record<string, string> = { 'Content-Type': 'application/json' };
      const token = getAkkioAccessToken();
      if (token) headers.Authorization = `Bearer ${token}`;
      const res = await fetch(`${apiBase}/predict`, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          app_definition: buildAppDefinitionPayload(definition),
          ...body,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(String(data.detail || 'Prediction failed'));
      return data as LivePrediction & { baseline?: Record<string, string | number>; predictConfig?: PredictConfig };
    },
    [apiBase, definition],
  );

  const syncFromLiveData = useCallback(async () => {
    setSyncing(true);
    setError(null);
    try {
      const data = await postPredict({ refresh_baseline_only: true });
      const cfg = data.predictConfig || predictConfig;
      const syncFields = cfg?.fields?.length
        ? cfg.fields.map((f) => ({
            key: f.key,
            label: f.label,
            unit: f.unit,
            inputType: f.inputType,
            options: f.options,
          }))
        : fields;
      const baseline = data.baseline || cfg?.baseline || {};
      setValues(baselineToForm(syncFields, baseline));
      if (cfg?.targetField) setTargetField(cfg.targetField);
      setBaselineLoaded(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not load live data');
    } finally {
      setSyncing(false);
    }
  }, [fields, postPredict, predictConfig]);

  useEffect(() => {
    if (!apiBase || baselineLoaded) return;
    const stored = predictConfig?.baseline || {};
    if (Object.keys(stored).length > 0) return;
    void syncFromLiveData();
  }, [apiBase, baselineLoaded, predictConfig?.baseline, syncFromLiveData]);

  const runPredict = useCallback(async () => {
    setLoading(true);
    setError(null);
    setResult(null);
    const started = Date.now();
    try {
      const features: Record<string, string | number> = {};
      fields.forEach((f) => {
        const raw = values[f.key];
        if (raw === '' || raw == null) return;
        if ((f.inputType || 'number') === 'number') {
          features[f.key] = Number(raw) || 0;
        } else {
          features[f.key] = raw;
        }
      });
      const data = await postPredict({
        features,
        prompt: scenario.trim(),
        target_field: targetField,
      });
      const elapsed = Date.now() - started;
      if (elapsed < MIN_PREDICT_UI_MS) {
        await new Promise((resolve) => setTimeout(resolve, MIN_PREDICT_UI_MS - elapsed));
      }
      setResult(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Prediction failed');
    } finally {
      setLoading(false);
    }
  }, [fields, postPredict, scenario, targetField, values]);

  if (!definition) return null;

  return (
    <Box sx={{ maxWidth: 1000, mx: 'auto', pb: 10 }}>
      <Stack direction="row" spacing={1} alignItems="center" sx={{ mb: 2 }}>
        <TrendingUpIcon color="primary" />
        <Typography variant="h5" fontWeight={700}>Predict</Typography>
      </Stack>
      <Typography variant="body2" color="text.secondary" sx={{ mb: 3 }}>
        {predictConfig?.description ||
          'Choose any column from your uploaded file. Fill the other columns, then run Predict.'}
      </Typography>

      <Grid container spacing={3}>
        <Grid item xs={12} md={5}>
          <Card variant="outlined">
            <CardContent>
              <Stack direction="row" justifyContent="space-between" alignItems="center" sx={{ mb: 2 }}>
                <Typography variant="subtitle1" fontWeight={600}>Inputs</Typography>
                <Button
                  size="small"
                  startIcon={<SyncIcon />}
                  onClick={syncFromLiveData}
                  disabled={syncing}
                >
                  {syncing ? 'Syncing…' : 'Sync from data'}
                </Button>
              </Stack>
              <Stack spacing={2}>
                <FormControl size="small" fullWidth>
                  <InputLabel id="predict-target-label">Column to predict</InputLabel>
                  <Select
                    labelId="predict-target-label"
                    label="Column to predict"
                    value={targetField}
                    onChange={(e) => setTargetField(String(e.target.value))}
                  >
                    {fields.map((f) => (
                      <MenuItem key={f.key} value={f.key}>
                        {f.label}
                      </MenuItem>
                    ))}
                  </Select>
                </FormControl>
                <TextField
                  label="Scenario prompt (optional)"
                  placeholder="What if defect rate rises 10%?"
                  size="small"
                  multiline
                  minRows={2}
                  value={scenario}
                  onChange={(e) => setScenario(e.target.value)}
                />
                {inputFields.map((f) => {
                  const inputType = f.inputType || 'number';
                  if (inputType === 'select' && (f.options?.length || 0) > 0) {
                    return (
                      <FormControl key={f.key} size="small" fullWidth>
                        <InputLabel id={`predict-in-${f.key}`}>{f.label}</InputLabel>
                        <Select
                          labelId={`predict-in-${f.key}`}
                          label={f.label}
                          value={values[f.key] ?? ''}
                          onChange={(e) => setValues((v) => ({ ...v, [f.key]: String(e.target.value) }))}
                        >
                          {(f.options || []).map((opt) => (
                            <MenuItem key={opt} value={opt}>
                              {opt}
                            </MenuItem>
                          ))}
                        </Select>
                      </FormControl>
                    );
                  }
                  return (
                    <TextField
                      key={f.key}
                      label={fieldLabel(f)}
                      type={inputType === 'number' ? 'number' : 'text'}
                      size="small"
                      placeholder={baselineLoaded ? undefined : 'Sync from data first'}
                      value={values[f.key] ?? ''}
                      onChange={(e) => setValues((v) => ({ ...v, [f.key]: e.target.value }))}
                    />
                  );
                })}
                <Button variant="contained" onClick={runPredict} disabled={loading || !baselineLoaded || !targetField}>
                  {loading ? 'Running forecast…' : 'Predict'}
                </Button>
                {!baselineLoaded ? (
                  <Typography variant="caption" color="text.secondary">
                    Sync from data first so inputs match your uploaded columns.
                  </Typography>
                ) : null}
                {error ? <Typography color="error" variant="body2">{error}</Typography> : null}
              </Stack>
            </CardContent>
          </Card>
        </Grid>
        <Grid item xs={12} md={7}>
          <Card variant="outlined" sx={{ minHeight: 320 }}>
            <CardContent>
              <Typography variant="subtitle1" fontWeight={600} sx={{ mb: 2 }}>Forecast indicators</Typography>
              {loading ? (
                <Stack spacing={2} alignItems="center" sx={{ py: 6 }}>
                  <CircularProgress size={36} />
                  <Typography variant="body2" color="text.secondary">
                    Running forecast against your operational data…
                  </Typography>
                  <LinearProgress sx={{ width: '100%', maxWidth: 360 }} />
                </Stack>
              ) : !result ? (
                <Typography variant="body2" color="text.secondary">
                  Choose a target column, fill the other fields, and click Predict.
                </Typography>
              ) : (
                <PredictionIndicators result={result} />
              )}
            </CardContent>
          </Card>
        </Grid>
      </Grid>
    </Box>
  );
}
