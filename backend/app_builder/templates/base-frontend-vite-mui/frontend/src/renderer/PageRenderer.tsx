import { Box, Chip, Grid, Paper, Typography } from '@mui/material';
import BlockRenderer from './BlockRenderer';
import { shouldShowPageSubtitle } from './displayUtils';
import { PageFilterProvider } from './PageFilterContext';
import { useAppDefinition } from './useAppDefinition';
import { DataUploadHint } from '../components/data/DataUploadButton';
import RecordsWorkspace from './RecordsWorkspace';
import ReviewWorkspace from './ReviewWorkspace';
import { reviewModelOf } from './reviewStore';
import { applyRowsToDefinition, recordModelOf } from './localRecords';
import { authModelOf, filterRowsForSession, loadSession, roleOf } from '../auth/appAuth';

type Block = Record<string, unknown>;

const CHART_TYPES = new Set(['lineChart', 'barChart', 'pieChart']);

function isChartBlock(block: Block): boolean {
  return CHART_TYPES.has(String(block.type));
}

type Segment =
  | { kind: 'single'; block: Block; index: number }
  | { kind: 'chartGrid'; blocks: Block[]; startIndex: number };

function segmentBlocks(blocks: Block[]): Segment[] {
  const segments: Segment[] = [];
  let i = 0;
  while (i < blocks.length) {
    const block = blocks[i];
    if (!isChartBlock(block)) {
      segments.push({ kind: 'single', block, index: i });
      i += 1;
      continue;
    }
    const run: Block[] = [];
    const start = i;
    while (i < blocks.length && isChartBlock(blocks[i])) {
      run.push(blocks[i]);
      i += 1;
    }
    segments.push({ kind: 'chartGrid', blocks: run, startIndex: start });
  }
  return segments;
}

export default function PageRenderer({ pageId }: { pageId: string }) {
  const { definition: rawDefinition } = useAppDefinition();
  const definition = (() => {
    if (!rawDefinition) return null;
    const auth = authModelOf(rawDefinition);
    const model = recordModelOf(rawDefinition);
    const session = loadSession();
    if (!auth || !model || !session) return rawDefinition;
    const role = roleOf(auth, session.role);
    if (!role?.ownRecordsOnly) return rawDefinition;
    const all = ((rawDefinition.data || rawDefinition.mock || {})[model.dataKey] as Array<Record<string, unknown>>) || [];
    return applyRowsToDefinition(rawDefinition, filterRowsForSession(all, auth, session));
  })();
  if (!definition) return null;
  const page = definition.pages.find((p) => p.id === pageId);

  if (!page) {
    return <Typography color="error">Unknown page: {pageId}</Typography>;
  }

  if (reviewModelOf(definition)) {
    return (
      <Box sx={{ maxWidth: 1100, mx: 'auto' }}>
        <ReviewWorkspace pageId={pageId} />
      </Box>
    );
  }

  const segments = segmentBlocks(page.blocks);
  const showSubtitle = shouldShowPageSubtitle(page.subtitle, page.title);
  const isDashboard =
    pageId === 'dashboard' ||
    page.title.toLowerCase() === 'dashboard' ||
    definition.navigation[0]?.pageId === pageId;
  const isSapDomain =
    definition.meta?.domain === 'sap' ||
    (definition.meta?.capabilities || []).includes('sap_similar_tickets');
  const isOthersApp = ['others', 'other', 'general'].includes(String(definition.meta?.domain || '').toLowerCase());

  const agent =
    page.kind === 'agent' || pageId.startsWith('agent_')
      ? (definition.meta?.agents || []).find((a) => a.pageId === pageId)
      : undefined;
  const agentCore = agent ? agent.name.replace(/\s+agent$/i, '') : '';

  return (
    <PageFilterProvider>
      <Box sx={{ maxWidth: 1440, mx: 'auto' }}>
        {isDashboard && !isSapDomain && !isOthersApp ? <DataUploadHint /> : null}
        {agent ? (
          <Paper
            elevation={0}
            sx={{
              p: 2.5,
              mb: 3,
              borderRadius: 2.5,
              border: '1px solid',
              borderColor: 'divider',
              display: 'flex',
              alignItems: 'center',
              gap: 2,
              flexWrap: 'wrap',
            }}
          >
            <Chip label={agent.badge} color="primary" size="small" sx={{ fontWeight: 700 }} />
            <Box sx={{ flex: 1, minWidth: 220 }}>
              <Typography variant="h6" fontWeight={700} letterSpacing="-0.01em">
                {agentCore} Overview
              </Typography>
              {agent.objective ? (
                <Typography variant="body2" color="text.secondary">
                  {agent.objective}
                </Typography>
              ) : null}
              {agent.summary ? (
                <Typography variant="body2" fontWeight={600} color="text.primary" sx={{ mt: 0.75 }}>
                  {agent.summary}
                </Typography>
              ) : null}
            </Box>
            {agent.kpi?.label ? (
              <Chip
                variant="outlined"
                size="small"
                label={agent.named ? agent.kpi.label : `KPI: ${agent.kpi.label}`}
              />
            ) : null}
          </Paper>
        ) : null}
        {isOthersApp ? <RecordsWorkspace pageId={pageId} /> : null}
        {showSubtitle && !agent ? (
          <Typography variant="body2" color="text.secondary" sx={{ mb: 2.5 }}>
            {page.subtitle}
          </Typography>
        ) : null}
        {segments.length === 0 ? (
          <Typography variant="body2" color="text.secondary">
            No widgets configured for this page yet. Use Upload data on the dashboard or refresh after regenerating
            the app.
          </Typography>
        ) : null}
        {segments.map((seg) => {
          if (seg.kind === 'single') {
            return (
              <BlockRenderer
                key={`${pageId}-${seg.index}`}
                block={seg.block}
                definition={definition}
                pageId={pageId}
                pageTitle={page.title}
                pageBlocks={page.blocks}
              />
            );
          }
          const multi = seg.blocks.length > 1;
          return (
            <Grid container spacing={2.5} sx={{ mb: 3 }} key={`${pageId}-charts-${seg.startIndex}`}>
              {seg.blocks.map((block, j) => (
                <Grid
                  item
                  xs={12}
                  md={multi ? 6 : 12}
                  lg={multi && seg.blocks.length >= 3 ? 4 : multi ? 6 : 12}
                  key={`${pageId}-${seg.startIndex + j}`}
                >
                  <BlockRenderer
                    block={block}
                    definition={definition}
                    pageId={pageId}
                    pageTitle={page.title}
                    pageBlocks={page.blocks}
                    layout="grid"
                  />
                </Grid>
              ))}
            </Grid>
          );
        })}
      </Box>
    </PageFilterProvider>
  );
}
