import { getAkkioAccessToken, getAkkioApiBase } from './akkioApi';
import { appStorageScope } from './appStorage';
import type { AppDefinition } from './useAppDefinition';

export type ReviewModel = {
  reviewPageId: string;
  savedPageId: string;
  rulesPageId: string;
  documentLabel: string;
  jobMatch?: boolean;
  rules?: string[];
};

export type Rating = 'strong' | 'needs_work' | 'missing';
export type Priority = 'high' | 'medium' | 'low';

export type ReviewResult = {
  isExpectedDocument: boolean;
  summary: string;
  sections: Array<{ name: string; rating: Rating; feedback: string }>;
  strengths: Array<{ point: string; evidence: string }>;
  improvements: Array<{ priority: Priority; issue: string; suggestion: string; evidence: string }>;
  rewrites: Array<{ original: string; improved: string; reason: string }>;
  missing: string[];
  nextSteps: string[];
  jobMatch: { found: string[]; notFound: string[] } | null;
  removedUnverified: number;
  truncated: boolean;
  documentText: string;
};

export type ReviewMessage = { role: 'user' | 'assistant'; content: string };

export type SavedReview = {
  id: string;
  name: string;
  createdAt: string;
  targetRole: string;
  result: ReviewResult;
  messages: ReviewMessage[];
};

const MAX_SAVED = 20;

// Used only when the browser refuses to store data (private mode or full storage).
let unsaved: SavedReview[] | null = null;

export function reviewModelOf(definition: AppDefinition | null): ReviewModel | null {
  const model = (definition?.meta as { reviewModel?: ReviewModel | null } | undefined)?.reviewModel;
  return model?.documentLabel ? model : null;
}

function storageKey(): string {
  return `akkio-reviews:${appStorageScope()}`;
}

export function loadReviews(): SavedReview[] {
  if (unsaved) return unsaved;
  try {
    const parsed = JSON.parse(window.localStorage.getItem(storageKey()) || '[]') as SavedReview[];
    return Array.isArray(parsed) ? parsed.filter((item) => item?.id && item?.result) : [];
  } catch {
    return [];
  }
}

/** Returns false when the browser could not store the reviews. */
function writeReviews(reviews: SavedReview[]): boolean {
  const next = reviews.slice(0, MAX_SAVED);
  try {
    window.localStorage.setItem(storageKey(), JSON.stringify(next));
    unsaved = null;
    return true;
  } catch {
    unsaved = next;
    return false;
  }
}

export function saveReview(review: SavedReview): boolean {
  return writeReviews([review, ...loadReviews().filter((item) => item.id !== review.id)]);
}

export function updateReviewMessages(id: string, messages: ReviewMessage[]): void {
  writeReviews(loadReviews().map((item) => (item.id === id ? { ...item, messages } : item)));
}

export function deleteReview(id: string): SavedReview[] {
  const next = loadReviews().filter((item) => item.id !== id);
  writeReviews(next);
  return next;
}

async function post<T>(path: string, body: FormData | string): Promise<T> {
  const base = getAkkioApiBase();
  if (!base) throw new Error('Open this app from its Akkio link to use the reviewer.');
  const headers: Record<string, string> = {};
  const token = getAkkioAccessToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  if (typeof body === 'string') headers['Content-Type'] = 'application/json';

  let response: Response;
  try {
    response = await fetch(`${base}${path}`, { method: 'POST', headers, body });
  } catch {
    throw new Error('Could not reach the reviewer. Check your connection and try again.');
  }
  const data = (await response.json().catch(() => null)) as (T & { detail?: unknown }) | null;
  if (!response.ok || !data) {
    if (response.status === 413) throw new Error('That file is too large. Upload a file under 10 MB.');
    throw new Error(typeof data?.detail === 'string' ? data.detail : 'The review did not finish. Try again.');
  }
  return data;
}

export function requestReview(input: {
  file: File | null;
  text: string;
  targetRole: string;
  jobDescription: string;
}): Promise<ReviewResult> {
  const form = new FormData();
  if (input.file) form.append('file', input.file);
  else form.append('text', input.text);
  form.append('target_role', input.targetRole);
  form.append('job_description', input.jobDescription);
  return post<ReviewResult>('/document-review', form);
}

export async function askAboutReview(review: SavedReview, question: string): Promise<string> {
  const data = await post<{ content: string }>(
    '/document-review/ask',
    JSON.stringify({ text: review.result.documentText, question, history: review.messages.slice(-8) }),
  );
  return data.content;
}

export function reviewAsText(review: SavedReview): string {
  const { result } = review;
  const lines: string[] = [`Review: ${review.name}`, new Date(review.createdAt).toLocaleString()];
  if (review.targetRole) lines.push(`Target role: ${review.targetRole}`);
  const add = (title: string, items: string[]) => {
    if (items.length) lines.push('', title.toUpperCase(), ...items.map((item) => `- ${item}`));
  };
  lines.push('', 'SUMMARY', result.summary);
  add('Sections', result.sections.map((s) => `${s.name} (${s.rating.replace('_', ' ')}): ${s.feedback}`));
  add('What works', result.strengths.map((s) => `${s.point} ("${s.evidence}")`));
  add('What to improve', result.improvements.map((i) => `[${i.priority}] ${i.issue} ${i.suggestion}`));
  add('Suggested rewrites', result.rewrites.map((r) => `Before: ${r.original}\n  After: ${r.improved}`));
  add('Missing', result.missing);
  add('Job description terms found', result.jobMatch?.found || []);
  add('Job description terms not found', result.jobMatch?.notFound || []);
  add('Next steps', result.nextSteps);
  return `${lines.join('\n')}\n`;
}
