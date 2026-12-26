/** Agentic Builder — user-selected app domain (not LLM-inferred). */

export const AGENTIC_DOMAIN_RETAIL = 'retail';
export const AGENTIC_DOMAIN_MANUFACTURING = 'manufacturing';
export const AGENTIC_DOMAIN_OTHERS = 'others';

/** @deprecated Legacy SAP similarity apps only — not in the domain dropdown. */
export const AGENTIC_DOMAIN_SAP = 'sap';

export const AGENTIC_DOMAINS = [
    {
        id: AGENTIC_DOMAIN_MANUFACTURING,
        label: 'Manufacturing',
        description: 'Production, vendors, materials, quality, plant KPIs (upload CSV/Excel)',
    },
    {
        id: AGENTIC_DOMAIN_RETAIL,
        label: 'Retail',
        description: 'E-commerce, catalog, orders, customers',
    },
    {
        id: AGENTIC_DOMAIN_OTHERS,
        label: 'Others',
        description: 'Any app you describe — timesheets, expenses, travel, resume review, and more',
    },
];

export function getAgenticDomainLabel(id) {
    return AGENTIC_DOMAINS.find((d) => d.id === id)?.label || 'Select domain';
}