import React from 'react';
import { getKpiAgentEntries, kpiAgentsOverallPct } from './agentPipeline';

const STAGE_LABELS = {
    spec: 'Deriving spec',
    bind: 'Binding data columns',
    cards: 'Computing KPI cards',
    charts: 'Building charts',
    assemble: 'Assembling screen',
    code: 'Writing code',
    route: 'Wiring route',
    verify: 'Verifying',
};

const statusColor = (status) => {
    switch (status) {
        case 'complete':
            return '#16a34a';
        case 'running':
            return '#2563eb';
        case 'error':
            return '#dc2626';
        default:
            return '#94a3b8';
    }
};

const ProgressBar = ({ pct, color, height = 8 }) => (
    <div style={{ width: '100%', height, borderRadius: height, background: '#e2e8f0', overflow: 'hidden' }}>
        <div
            style={{
                width: `${Math.max(0, Math.min(100, pct))}%`,
                height: '100%',
                background: color,
                borderRadius: height,
                transition: 'width 0.35s ease',
            }}
        />
    </div>
);

/** Live per-KPI agent cards with a percentage bar for each agent and an overall bar. */
const KpiAgentsPanel = ({ agents, embedded = false }) => {
    const entries = getKpiAgentEntries(agents);
    if (!entries.length) return null;
    const overall = kpiAgentsOverallPct(entries);
    const done = entries.filter(([, i]) => i.status === 'complete').length;
    const building = entries.some(([, i]) => i.status === 'running');

    return (
        <div
            style={{
                maxWidth: 900,
                margin: embedded ? 0 : '0 auto 28px auto',
                background: 'white',
                borderRadius: 10,
                border: '1px solid #e2e8f0',
                boxShadow: '0 1px 3px rgba(0,0,0,0.06)',
                padding: 20,
            }}
        >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 8 }}>
                <div>
                    <h3 style={{ margin: 0, fontSize: 17, color: '#0f172a' }}>AI Agents</h3>
                    <p style={{ margin: '4px 0 0', fontSize: 13, color: '#64748b' }}>
                        One screen per agent, built in parallel — {done}/{entries.length} complete
                        {building ? ' · building now' : ''}
                    </p>
                </div>
                <span style={{ fontSize: 22, fontWeight: 700, color: overall === 100 ? '#16a34a' : '#2563eb' }}>{overall}%</span>
            </div>
            <ProgressBar pct={overall} color={overall === 100 ? '#16a34a' : '#2563eb'} height={10} />

            <div style={{ display: 'grid', gap: 12, marginTop: 18 }}>
                {entries.map(([id, info]) => {
                    const status = info.status || 'pending';
                    const pct = status === 'complete' ? 100 : info.progress_pct || 0;
                    const last = info.progress?.length ? info.progress[info.progress.length - 1]?.text : info.message;
                    const color = statusColor(status);
                    return (
                        <div
                            key={id}
                            style={{
                                border: '1px solid #e2e8f0',
                                borderLeft: `4px solid ${color}`,
                                borderRadius: 8,
                                padding: '12px 14px',
                                background: status === 'running' ? '#f8fbff' : 'white',
                            }}
                        >
                            <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 8 }}>
                                <span
                                    style={{
                                        fontSize: 11,
                                        fontWeight: 700,
                                        color: '#1d4ed8',
                                        background: '#dbeafe',
                                        borderRadius: 10,
                                        padding: '2px 9px',
                                    }}
                                >
                                    {info.badge || `Agent ${info.agent_index || ''}`}
                                </span>
                                <strong style={{ fontSize: 14, color: '#0f172a', flex: 1 }}>
                                    {info.agent_name || id}
                                    {info.objective ? (
                                        <span style={{ fontWeight: 400, color: '#64748b' }}> · {info.objective}</span>
                                    ) : info.kpi ? (
                                        <span style={{ fontWeight: 400, color: '#64748b' }}> · {info.kpi}</span>
                                    ) : null}
                                </strong>
                                <span style={{ fontSize: 11, color, fontWeight: 700, textTransform: 'uppercase' }}>
                                    {status === 'running' && info.stage ? STAGE_LABELS[info.stage] || info.stage : status}
                                </span>
                                <span style={{ fontSize: 14, fontWeight: 700, color, minWidth: 44, textAlign: 'right' }}>{pct}%</span>
                            </div>
                            <ProgressBar pct={pct} color={color} />
                            <div
                                style={{
                                    marginTop: 8,
                                    fontSize: 12,
                                    color: status === 'error' ? '#b91c1c' : '#475569',
                                    fontFamily: 'Monaco, Consolas, monospace',
                                    whiteSpace: 'nowrap',
                                    overflow: 'hidden',
                                    textOverflow: 'ellipsis',
                                }}
                                title={last}
                            >
                                {last}
                            </div>
                        </div>
                    );
                })}
            </div>
        </div>
    );
};

export default KpiAgentsPanel;
