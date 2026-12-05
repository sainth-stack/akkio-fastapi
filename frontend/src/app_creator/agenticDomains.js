/** Agentic Builder — user-selected app domain (not LLM-inferred). */

export const AGENTIC_DOMAIN_RETAIL = 'retail';
export const AGENTIC_DOMAIN_MANUFACTURING = 'manufacturing';
export const AGENTIC_DOMAIN_SUPPORT = 'support';
export const AGENTIC_DOMAIN_GENERAL = 'general';

/** @deprecated Legacy SAP similarity apps only — not offered for new builds. */
export const AGENTIC_DOMAIN_SAP = 'sap';

export const AGENTIC_DOMAINS = [
    {
        id: AGENTIC_DOMAIN_MANUFACTURING,
        label: 'Manufacturing',
        description: 'Production, vendors, materials, quality, plant KPIs (upload CSV/Excel)',
    },
    {
        id: AGENTIC_DOMAIN_SUPPORT,
        label: 'IT / Service Desk',
        description: 'Helpdesk tickets, status, priority, agents, volume trends from your file',
    },
    {
        id: AGENTIC_DOMAIN_RETAIL,
        label: 'Retail (E-Commerce)',
        description: 'Online store, catalog, cart, orders, customers',
    },
    {
        id: AGENTIC_DOMAIN_GENERAL,
        label: 'Business data (upload)',
        description: 'Any tabular CSV/Excel — auto KPIs, charts, and analytics',
    },
];

export function getAgenticDomainLabel(id) {
    return AGENTIC_DOMAINS.find((d) => d.id === id)?.label || 'Select domain';
}