import React from 'react';
import ChatSidebarSection from './ChatSidebarSection';
import {
    AGENTIC_DOMAIN_SAP,
    AGENTIC_DOMAIN_OTHERS,
    AGENTIC_DOMAIN_MANUFACTURING,
    AGENTIC_DOMAIN_RETAIL,
} from './agenticDomains';
import {
    SAMPLE_PROMPT_TEMPLATES,
    SUPPORT_PROMPT_TEMPLATES,
    GENERAL_UPLOAD_PROMPT,
    OTHERS_PROMPT_TEMPLATES,
} from './utils/samplePromptTemplates';
import { sapTemplatesForDomain } from './utils/sapPromptTemplates';
import './SamplePromptTemplates.css';

function templatesForDomain(selectedDomain) {
    if (selectedDomain === AGENTIC_DOMAIN_SAP) {
        return sapTemplatesForDomain(AGENTIC_DOMAIN_SAP);
    }
    if (selectedDomain === AGENTIC_DOMAIN_OTHERS) {
        return [...OTHERS_PROMPT_TEMPLATES, ...SUPPORT_PROMPT_TEMPLATES, GENERAL_UPLOAD_PROMPT];
    }
    if (selectedDomain === AGENTIC_DOMAIN_MANUFACTURING) {
        return SAMPLE_PROMPT_TEMPLATES;
    }
    if (selectedDomain === AGENTIC_DOMAIN_RETAIL) {
        return SAMPLE_PROMPT_TEMPLATES.slice(0, 1);
    }
    return SAMPLE_PROMPT_TEMPLATES;
}

export default function SamplePromptTemplates({ onSelect, disabled, selectedDomain }) {
    const templates = templatesForDomain(selectedDomain);
    const count = templates.length;

    return (
        <ChatSidebarSection
            title="Prompt templates"
            summary={`${count} samples`}
            defaultOpen={false}
        >
            <p className="sample-prompt-templates__hint">
                Attach your CSV or Excel in chat, then click Use — or paste the sample and upload your file.
            </p>
            <div className="sample-prompt-templates__list">
                {templates.map((t) => (
                    <article key={t.id} className="sample-prompt-templates__card">
                        <header className="sample-prompt-templates__card-head">
                            <div>
                                <h3 className="sample-prompt-templates__item-title">{t.title}</h3>
                                <p className="sample-prompt-templates__item-sub">{t.subtitle}</p>
                            </div>
                            <button
                                type="button"
                                className="sample-prompt-templates__use"
                                disabled={disabled}
                                onClick={() => onSelect && onSelect(t.prompt)}
                            >
                                Use
                            </button>
                        </header>
                        <pre className="sample-prompt-templates__preview">{t.prompt}</pre>
                    </article>
                ))}
            </div>
        </ChatSidebarSection>
    );
}