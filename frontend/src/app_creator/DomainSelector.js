import React from 'react';
import ChatSidebarSection from './ChatSidebarSection';
import { AGENTIC_DOMAINS, getAgenticDomainLabel } from './agenticDomains';

/**
 * Required for Agentic Builder — pick domain before describing the app.
 */
const DomainSelector = ({ value, onChange, disabled, required }) => {
    const summary = value ? getAgenticDomainLabel(value) : (required ? 'Required' : 'Not set');

    return (
        <ChatSidebarSection
            title="App domain"
            summary={summary}
            defaultOpen={!value}
            className="domain-selector-section"
        >
            <p className="domain-selector-hint">
                Upload a CSV or Excel in chat — your rows power every table, KPI, and chart. Pick the closest domain.
            </p>
            <select
                className="domain-selector-select"
                value={value || ''}
                onChange={(e) => onChange?.(e.target.value)}
                disabled={disabled}
                aria-label="App domain"
                required={required}
            >
                <option value="" disabled>Select domain…</option>
                {AGENTIC_DOMAINS.map((d) => (
                    <option key={d.id} value={d.id}>
                        {d.label}
                    </option>
                ))}
            </select>
            {value && (
                <p className="domain-selector-desc">
                    {AGENTIC_DOMAINS.find((d) => d.id === value)?.description}
                </p>
            )}
        </ChatSidebarSection>
    );
};

export default DomainSelector;
