import React, { useEffect, useRef, useState } from 'react';
import { IoCloudUploadOutline } from './AppBuilderIcons';
import { apiFetch } from '../utils/api';

const Row = ({ title, status, tone, detail, onUpload, disabled }) => (
    <li className="required-doc">
        <div className="required-doc-text">
            <strong>{title}</strong>
            <span>{detail}</span>
        </div>
        <span className={`required-doc-status ${tone}`}>{status}</span>
        {onUpload && (
            <button type="button" className="upload-required-secondary" onClick={onUpload} disabled={disabled}>
                Upload
            </button>
        )}
    </li>
);

/**
 * Shown before the first build when a document is missing. Says which one, creates the
 * policy document if it was not uploaded, and waits for the user to approve or revise it.
 */
const RequiredDocsDialog = ({
    prompt,
    data,
    rag,
    dataRequired,
    needsPolicy,
    domain,
    modelName,
    uploadError,
    onUploadData,
    onUploadRag,
    onClose,
    onProceed,
}) => {
    const [phase, setPhase] = useState('missing'); // missing | creating | review | error
    const [draft, setDraft] = useState(null);
    const [feedback, setFeedback] = useState('');
    const [error, setError] = useState('');
    const abortRef = useRef(null);

    useEffect(() => () => abortRef.current?.abort(), []);

    // An upload made while the dialog is open replaces the draft.
    useEffect(() => {
        if (!rag?.text) return;
        abortRef.current?.abort();
        setDraft(null);
        setPhase('missing');
    }, [rag]);

    const policyMissing = needsPolicy && !rag?.text;
    const dataMissing = !data?.rows?.length;
    const blocked = dataMissing && dataRequired;

    const createPolicy = async (notes = '') => {
        abortRef.current?.abort();
        const controller = new AbortController();
        abortRef.current = controller;
        setPhase('creating');
        setError('');
        try {
            const res = await apiFetch('/app-builder/rag-document/generate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                signal: controller.signal,
                body: JSON.stringify({
                    prompt,
                    domain: domain || '',
                    columns: data?.columns || [],
                    sample_rows: (data?.rows || []).slice(0, 5),
                    previous_text: notes ? (draft?.text || '') : '',
                    feedback: notes,
                    model_name: modelName || null,
                }),
            });
            const body = await res.json().catch(() => ({}));
            if (!res.ok || !body.text) {
                throw new Error(typeof body.detail === 'string' ? body.detail : 'The policy document could not be created.');
            }
            if (controller.signal.aborted) return;
            setDraft(body);
            setFeedback('');
            setPhase('review');
        } catch (err) {
            if (controller.signal.aborted) return;
            setError(err?.message || 'The policy document could not be created.');
            setPhase('error');
        }
    };

    const policyRow = {
        missing: ['Not uploaded', 'missing', 'We will create it from your prompt, and you approve it before it is used.'],
        creating: [draft ? 'Regenerating…' : 'Creating…', 'working', 'You did not upload a policy document, so we are writing one.'],
        review: ['Created', 'done', `${draft?.filename || ''} · waiting for your approval`],
        error: ['Not created', 'missing', error],
    }[phase];

    const title = {
        missing: policyMissing || dataMissing ? 'Some documents are not uploaded' : 'All documents are ready',
        creating: 'Creating your policy document',
        review: 'Policy document created. Please review it',
        error: 'The policy document was not created',
    }[phase];

    return (
        <div className="upload-required-overlay" role="dialog" aria-modal="true" aria-labelledby="required-docs-title">
            <div className={`upload-required-dialog required-docs${phase === 'review' ? ' wide' : ''}`}>
                <button type="button" className="upload-required-close" aria-label="Close" onClick={onClose}>×</button>
                <div className="upload-required-icon"><IoCloudUploadOutline size={22} /></div>
                <h3 id="required-docs-title">{title}</h3>

                <ul className="required-doc-list" aria-live="polite">
                    <Row
                        title="Data file (CSV or Excel)"
                        status={dataMissing ? 'Not uploaded' : 'Uploaded'}
                        tone={dataMissing ? 'missing' : 'done'}
                        detail={
                            !dataMissing ? `${data.filename} · ${data.rows.length} rows`
                                : dataRequired ? 'Your prompt uses uploaded data, so this file is needed.'
                                    : 'Without it, the app is built with sample data.'
                        }
                        onUpload={dataMissing ? onUploadData : null}
                        disabled={phase === 'creating'}
                    />
                    {needsPolicy && (
                        <Row
                            title="Policy document (for the RAG assistant)"
                            status={policyMissing ? policyRow[0] : 'Uploaded'}
                            tone={policyMissing ? policyRow[1] : 'done'}
                            detail={policyMissing ? policyRow[2] : rag.filename}
                            onUpload={policyMissing ? onUploadRag : null}
                        />
                    )}
                </ul>

                {uploadError && <div className="chat-upload-error">{uploadError}</div>}

                {phase === 'review' && draft && (
                    <>
                        <pre className="required-doc-preview" tabIndex={0}>{draft.text}</pre>
                        <label className="required-doc-feedback">
                            What should change? (optional)
                            <textarea
                                rows={2}
                                value={feedback}
                                onChange={(e) => setFeedback(e.target.value)}
                                placeholder="e.g. Orders above ₹5 lakh need CFO approval"
                            />
                        </label>
                    </>
                )}

                <div className="upload-required-actions">
                    {phase === 'missing' && (
                        <button
                            type="button"
                            className="upload-required-primary"
                            disabled={blocked}
                            onClick={() => (policyMissing ? createPolicy() : onProceed(rag))}
                        >
                            {blocked ? 'Upload the data file to continue'
                                : policyMissing ? 'Continue and create the policy' : 'Continue'}
                        </button>
                    )}
                    {phase === 'creating' && <span className="required-doc-spinner" aria-label="Creating" />}
                    {phase === 'review' && (
                        <>
                            <button type="button" className="upload-required-secondary" onClick={() => createPolicy(feedback.trim())}>
                                {feedback.trim() ? 'Regenerate with changes' : 'Regenerate'}
                            </button>
                            <button
                                type="button"
                                className="upload-required-primary"
                                disabled={Boolean(feedback.trim())}
                                title={feedback.trim() ? 'Regenerate to apply your changes, or clear the box' : undefined}
                                onClick={() => onProceed(draft)}
                            >
                                Approve and continue
                            </button>
                        </>
                    )}
                    {phase === 'error' && (
                        <>
                            <button type="button" className="upload-required-secondary" onClick={() => onProceed(null)}>
                                Continue without it
                            </button>
                            <button type="button" className="upload-required-primary" onClick={() => createPolicy(feedback.trim())}>
                                Try again
                            </button>
                        </>
                    )}
                </div>
            </div>
        </div>
    );
};

export default RequiredDocsDialog;
