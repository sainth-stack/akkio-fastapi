import { useEffect, useRef, useState, type DragEvent, type ReactNode } from 'react';
import {
  Alert,
  Box,
  Button,
  Chip,
  IconButton,
  LinearProgress,
  Paper,
  Stack,
  Tab,
  Tabs,
  TextField,
  Tooltip,
  Typography,
} from '@mui/material';
import AddIcon from '@mui/icons-material/Add';
import CloseIcon from '@mui/icons-material/Close';
import ContentCopyIcon from '@mui/icons-material/ContentCopy';
import DeleteOutlineIcon from '@mui/icons-material/DeleteOutline';
import DescriptionIcon from '@mui/icons-material/Description';
import DownloadIcon from '@mui/icons-material/Download';
import UploadFileIcon from '@mui/icons-material/UploadFile';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { ChatMessageContent } from '../components/chat/chatMessageContent';
import {
  askAboutReview,
  deleteReview,
  loadReviews,
  requestReview,
  reviewAsText,
  reviewModelOf,
  saveReview,
  updateReviewMessages,
  type Priority,
  type Rating,
  type ReviewModel,
  type SavedReview,
} from './reviewStore';
import { useAppDefinition } from './useAppDefinition';

const ACCEPT = '.pdf,.docx,.txt,.md';
const MAX_FILE_BYTES = 10 * 1024 * 1024;

const RATING: Record<Rating, { label: string; color: 'success' | 'warning' | 'error' }> = {
  strong: { label: 'Strong', color: 'success' },
  needs_work: { label: 'Needs work', color: 'warning' },
  missing: { label: 'Missing', color: 'error' },
};

const PRIORITY: Record<Priority, { label: string; color: 'error' | 'warning' | 'default' }> = {
  high: { label: 'High priority', color: 'error' },
  medium: { label: 'Medium', color: 'warning' },
  low: { label: 'Low', color: 'default' },
};

function Panel({ title, children }: { title: string; children: ReactNode }) {
  return (
    <Paper variant="outlined" sx={{ p: 2.5, borderRadius: 2.5, height: '100%' }}>
      <Typography variant="subtitle1" component="h2" fontWeight={700} sx={{ mb: 1.5 }}>
        {title}
      </Typography>
      {children}
    </Paper>
  );
}

function Quote({ children }: { children: ReactNode }) {
  return (
    <Typography
      variant="body2"
      color="text.secondary"
      sx={{ mt: 0.5, pl: 1.5, borderLeft: '3px solid', borderColor: 'divider', whiteSpace: 'pre-wrap' }}
    >
      {children}
    </Typography>
  );
}

function ReviewForm({ model, onReviewed }: { model: ReviewModel; onReviewed: (review: SavedReview) => void }) {
  const label = model.documentLabel;
  const inputRef = useRef<HTMLInputElement>(null);
  const [mode, setMode] = useState<'upload' | 'paste'>('upload');
  const [file, setFile] = useState<File | null>(null);
  const [text, setText] = useState('');
  const [targetRole, setTargetRole] = useState('');
  const [jobDescription, setJobDescription] = useState('');
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const chooseFile = (next: File | null | undefined) => {
    if (!next || loading) return;
    if (!/\.(pdf|docx|txt|md)$/i.test(next.name)) {
      setError('Upload a PDF, Word (.docx), or text file.');
      return;
    }
    if (next.size > MAX_FILE_BYTES) {
      setError('That file is larger than 10 MB. Upload a smaller file or paste the text.');
      return;
    }
    setError('');
    setFile(next);
  };

  const onDrop = (event: DragEvent) => {
    event.preventDefault();
    setDragging(false);
    chooseFile(event.dataTransfer.files?.[0]);
  };

  const ready = mode === 'upload' ? Boolean(file) : Boolean(text.trim());

  const submit = async () => {
    setLoading(true);
    setError('');
    try {
      const result = await requestReview({
        file: mode === 'upload' ? file : null,
        text,
        targetRole: targetRole.trim(),
        jobDescription: jobDescription.trim(),
      });
      onReviewed({
        id: `${Date.now()}`,
        name: mode === 'upload' && file ? file.name : `Pasted ${label}`,
        createdAt: new Date().toISOString(),
        targetRole: targetRole.trim(),
        result,
        messages: [],
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : 'The review did not finish. Try again.');
      setLoading(false);
    }
  };

  return (
    <Paper variant="outlined" sx={{ p: { xs: 2, sm: 3 }, borderRadius: 2.5, maxWidth: 820 }}>
      <Tabs value={mode} onChange={(_, value) => setMode(value)} sx={{ mb: 2 }}>
        <Tab value="upload" label="Upload file" disabled={loading} />
        <Tab value="paste" label="Paste text" disabled={loading} />
      </Tabs>
      {mode === 'upload' ? (
        <Box
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          sx={{
            p: 4,
            textAlign: 'center',
            border: '2px dashed',
            borderColor: dragging ? 'primary.main' : 'divider',
            bgcolor: dragging ? 'action.hover' : 'transparent',
            borderRadius: 2,
          }}
        >
          <input
            ref={inputRef}
            type="file"
            accept={ACCEPT}
            hidden
            onChange={(event) => {
              chooseFile(event.target.files?.[0]);
              event.target.value = '';
            }}
          />
          {file ? (
            <Stack direction="row" spacing={1} alignItems="center" justifyContent="center">
              <DescriptionIcon color="primary" />
              <Typography fontWeight={600} sx={{ wordBreak: 'break-word' }}>{file.name}</Typography>
              <IconButton size="small" aria-label="Remove file" onClick={() => setFile(null)} disabled={loading}>
                <CloseIcon fontSize="small" />
              </IconButton>
            </Stack>
          ) : (
            <>
              <UploadFileIcon color="action" sx={{ fontSize: 40, mb: 1 }} />
              <Typography sx={{ mb: 1.5 }}>Drop your {label} here</Typography>
              <Button variant="outlined" onClick={() => inputRef.current?.click()}>Choose file</Button>
              <Typography variant="caption" color="text.secondary" display="block" sx={{ mt: 1.5 }}>
                PDF, Word (.docx), or text, up to 10 MB
              </Typography>
            </>
          )}
        </Box>
      ) : (
        <TextField
          fullWidth
          multiline
          minRows={10}
          maxRows={20}
          label={`Full ${label} text`}
          value={text}
          onChange={(event) => setText(event.target.value)}
          disabled={loading}
        />
      )}
      {model.jobMatch ? (
        <Stack spacing={2} sx={{ mt: 2.5 }}>
          <TextField
            fullWidth
            label="Target role (optional)"
            value={targetRole}
            onChange={(event) => setTargetRole(event.target.value)}
            disabled={loading}
          />
          <TextField
            fullWidth
            multiline
            minRows={3}
            maxRows={10}
            label="Job description (optional)"
            helperText={`Add one to see which of its terms your ${label} already covers.`}
            value={jobDescription}
            onChange={(event) => setJobDescription(event.target.value)}
            disabled={loading}
          />
        </Stack>
      ) : null}
      {error ? <Alert severity="error" sx={{ mt: 2 }}>{error}</Alert> : null}
      {loading ? (
        <Box sx={{ mt: 2.5 }} role="status">
          <LinearProgress />
          <Typography variant="body2" color="text.secondary" sx={{ mt: 1 }}>
            Reading your {label} and checking the feedback against it…
          </Typography>
        </Box>
      ) : null}
      <Button variant="contained" size="large" onClick={submit} disabled={!ready || loading} sx={{ mt: 2.5 }}>
        Review {label}
      </Button>
      <Typography variant="caption" color="text.secondary" display="block" sx={{ mt: 1.5 }}>
        Your {label} is sent to the AI model for this review. Reviews are saved in this browser, not on the server.
      </Typography>
    </Paper>
  );
}

function AskPanel({ review, label }: { review: SavedReview; label: string }) {
  const [messages, setMessages] = useState(review.messages);
  const [question, setQuestion] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const ask = async () => {
    const asked = question.trim();
    if (!asked || loading) return;
    setLoading(true);
    setError('');
    try {
      const answer = await askAboutReview({ ...review, messages }, asked);
      const next = [
        ...messages,
        { role: 'user' as const, content: asked },
        { role: 'assistant' as const, content: answer },
      ];
      setMessages(next);
      updateReviewMessages(review.id, next);
      setQuestion('');
    } catch (e) {
      setError(e instanceof Error ? e.message : 'No answer came back. Try again.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <Panel title={`Ask about this ${label}`}>
      <Stack spacing={1.5}>
        {messages.map((message, index) => (
          <Box
            key={index}
            sx={{
              p: 1.5,
              borderRadius: 2,
              maxWidth: '90%',
              alignSelf: message.role === 'user' ? 'flex-end' : 'flex-start',
              bgcolor: message.role === 'user' ? 'primary.main' : 'action.hover',
              color: message.role === 'user' ? 'primary.contrastText' : 'text.primary',
            }}
          >
            <ChatMessageContent content={message.content} isUser={message.role === 'user'} />
          </Box>
        ))}
        {loading ? <LinearProgress /> : null}
        {error ? <Alert severity="error">{error}</Alert> : null}
        <Stack direction="row" spacing={1} alignItems="flex-start">
          <TextField
            fullWidth
            size="small"
            multiline
            maxRows={4}
            label="Your question"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault();
                void ask();
              }
            }}
            disabled={loading}
          />
          <Button variant="contained" onClick={ask} disabled={loading || !question.trim()} sx={{ minHeight: 40 }}>
            Ask
          </Button>
        </Stack>
        <Typography variant="caption" color="text.secondary">
          Check that suggested wording is true for you before you use it.
        </Typography>
      </Stack>
    </Panel>
  );
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      // The clipboard API is only available on https, and this app can be served over http.
      const area = document.createElement('textarea');
      area.value = text;
      area.style.position = 'fixed';
      area.style.opacity = '0';
      document.body.appendChild(area);
      area.select();
      document.execCommand('copy');
      area.remove();
    }
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1500);
  };
  return (
    <Tooltip title={copied ? 'Copied' : 'Copy rewrite'}>
      <IconButton size="small" aria-label="Copy rewrite" onClick={copy}>
        <ContentCopyIcon fontSize="small" />
      </IconButton>
    </Tooltip>
  );
}

function ReviewResultView({ review, label, onNew }: { review: SavedReview; label: string; onNew: () => void }) {
  const { result } = review;

  const download = () => {
    const url = URL.createObjectURL(new Blob([reviewAsText(review)], { type: 'text/plain' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = `${review.name.replace(/\.[^.]+$/, '')}-review.txt`;
    link.click();
    URL.revokeObjectURL(url);
  };

  return (
    <Stack spacing={2.5}>
      <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1.5} justifyContent="space-between">
        <Box>
          <Typography variant="h6" component="h1" fontWeight={700} sx={{ wordBreak: 'break-word' }}>{review.name}</Typography>
          <Typography variant="body2" color="text.secondary">
            {new Date(review.createdAt).toLocaleString()}
            {review.targetRole ? ` · Target role: ${review.targetRole}` : ''}
          </Typography>
        </Box>
        <Stack direction="row" spacing={1} alignItems="flex-start">
          <Button variant="outlined" startIcon={<DownloadIcon />} onClick={download}>Download</Button>
          <Button variant="contained" startIcon={<AddIcon />} onClick={onNew}>New review</Button>
        </Stack>
      </Stack>

      {!result.isExpectedDocument ? (
        <Alert severity="warning">This does not look like a {label}. Check that you uploaded the right file.</Alert>
      ) : null}
      {result.truncated ? (
        <Alert severity="info">This {label} is very long, so only the first part was reviewed.</Alert>
      ) : null}

      <Panel title="Summary">
        <Typography variant="body1">{result.summary}</Typography>
      </Panel>

      {result.sections.length ? (
        <Panel title="Section by section">
          <Stack spacing={1.5}>
            {result.sections.map((section) => (
              <Stack key={section.name} direction={{ xs: 'column', sm: 'row' }} spacing={{ xs: 0.5, sm: 2 }}>
                <Box sx={{ width: { sm: 190 }, flexShrink: 0 }}>
                  <Typography variant="body2" fontWeight={600}>{section.name}</Typography>
                  <Chip size="small" variant="outlined" label={RATING[section.rating].label} color={RATING[section.rating].color} sx={{ mt: 0.5 }} />
                </Box>
                <Typography variant="body2">{section.feedback}</Typography>
              </Stack>
            ))}
          </Stack>
        </Panel>
      ) : null}

      {result.improvements.length ? (
        <Panel title="What to improve">
          <Stack spacing={2}>
            {result.improvements.map((item, index) => (
              <Box key={index}>
                <Chip size="small" label={PRIORITY[item.priority].label} color={PRIORITY[item.priority].color} sx={{ mb: 0.5 }} />
                <Typography variant="body2" fontWeight={600}>{item.issue}</Typography>
                <Typography variant="body2">{item.suggestion}</Typography>
                {item.evidence ? <Quote>{item.evidence}</Quote> : null}
              </Box>
            ))}
          </Stack>
        </Panel>
      ) : null}

      {result.rewrites.length ? (
        <Panel title="Suggested rewrites">
          <Stack spacing={2.5}>
            {result.rewrites.map((item, index) => (
              <Box key={index}>
                <Typography variant="caption" color="text.secondary">Before</Typography>
                <Quote>{item.original}</Quote>
                <Stack direction="row" alignItems="center" spacing={0.5} sx={{ mt: 1 }}>
                  <Typography variant="caption" color="text.secondary">After</Typography>
                  <CopyButton text={item.improved} />
                </Stack>
                <Typography variant="body2" fontWeight={600}>{item.improved}</Typography>
                {item.reason ? <Typography variant="body2" color="text.secondary">{item.reason}</Typography> : null}
              </Box>
            ))}
            {result.rewrites.some((item) => item.improved.includes('[')) ? (
              <Typography variant="caption" color="text.secondary">
                Replace anything in [brackets] with your own true detail, or remove it.
              </Typography>
            ) : null}
          </Stack>
        </Panel>
      ) : null}

      {result.strengths.length || result.missing.length ? (
        <Box sx={{ display: 'grid', gap: 2.5, gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 340px), 1fr))' }}>
          {result.strengths.length ? (
            <Panel title="What works">
              <Stack spacing={1.5}>
                {result.strengths.map((item, index) => (
                  <Box key={index}>
                    <Typography variant="body2">{item.point}</Typography>
                    <Quote>{item.evidence}</Quote>
                  </Box>
                ))}
              </Stack>
            </Panel>
          ) : null}
          {result.missing.length ? (
            <Panel title={`Missing from this ${label}`}>
              <Box component="ul" sx={{ m: 0, pl: 2.5 }}>
                {result.missing.map((item) => <Typography component="li" variant="body2" key={item} sx={{ mb: 0.5 }}>{item}</Typography>)}
              </Box>
            </Panel>
          ) : null}
        </Box>
      ) : null}

      {result.jobMatch && result.jobMatch.found.length + result.jobMatch.notFound.length > 0 ? (
        <Panel title="Job description terms">
          {([['Found', result.jobMatch.found, 'success'], ['Not found', result.jobMatch.notFound, 'default']] as const).map(
            ([title, terms, color]) => (terms.length ? (
              <Box key={title} sx={{ mb: 1.5 }}>
                <Typography variant="body2" fontWeight={600} sx={{ mb: 0.75 }}>{title}</Typography>
                <Stack direction="row" flexWrap="wrap" useFlexGap spacing={1}>
                  {terms.map((term) => <Chip key={term} size="small" variant="outlined" label={term} color={color} />)}
                </Stack>
              </Box>
            ) : null),
          )}
          <Typography variant="caption" color="text.secondary">
            This looks for the exact wording. Add a term only if it is true for you.
          </Typography>
        </Panel>
      ) : null}

      {result.nextSteps.length ? (
        <Panel title="Next steps">
          <Box component="ol" sx={{ m: 0, pl: 2.5 }}>
            {result.nextSteps.map((item) => <Typography component="li" variant="body2" key={item} sx={{ mb: 0.5 }}>{item}</Typography>)}
          </Box>
        </Panel>
      ) : null}

      {result.removedUnverified > 0 ? (
        <Typography variant="caption" color="text.secondary">
          {result.removedUnverified} {result.removedUnverified === 1 ? 'item was' : 'items were'} left out because the
          details could not be found in your {label}.
        </Typography>
      ) : null}

      <AskPanel key={review.id} review={review} label={label} />
    </Stack>
  );
}

function SavedReviews({ label, onOpen, onNew }: { label: string; onOpen: (id: string) => void; onNew: () => void }) {
  const [reviews, setReviews] = useState(loadReviews);

  if (!reviews.length) {
    return (
      <Paper variant="outlined" sx={{ p: 4, borderRadius: 2.5, textAlign: 'center' }}>
        <Typography sx={{ mb: 2 }}>No saved reviews yet.</Typography>
        <Button variant="contained" onClick={onNew}>Review a {label}</Button>
      </Paper>
    );
  }
  return (
    <Stack spacing={1.5}>
      {reviews.map((review) => (
        <Paper key={review.id} variant="outlined" sx={{ p: 2, borderRadius: 2.5 }}>
          <Stack direction="row" spacing={1} alignItems="center">
            <Box sx={{ flex: 1, minWidth: 0 }}>
              <Typography fontWeight={600} noWrap>{review.name}</Typography>
              <Typography variant="body2" color="text.secondary">
                {new Date(review.createdAt).toLocaleString()}
                {review.targetRole ? ` · ${review.targetRole}` : ''}
              </Typography>
            </Box>
            <Button onClick={() => onOpen(review.id)}>Open</Button>
            <IconButton aria-label={`Delete ${review.name}`} onClick={() => setReviews(deleteReview(review.id))}>
              <DeleteOutlineIcon />
            </IconButton>
          </Stack>
        </Paper>
      ))}
    </Stack>
  );
}

export default function ReviewWorkspace({ pageId }: { pageId: string }) {
  const { definition } = useAppDefinition();
  const model = reviewModelOf(definition);
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const mounted = useRef(false);
  const [storageFull, setStorageFull] = useState(false);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  if (!definition || !model) return null;

  const reviewPath = definition.navigation.find((item) => item.pageId === model.reviewPageId)?.path || '/';
  // The open review is kept in the URL, so a refresh shows the same one.
  const openReview = (id: string | null) => navigate(id ? `${reviewPath}?review=${encodeURIComponent(id)}` : reviewPath);

  if (pageId === model.savedPageId) {
    return <SavedReviews label={model.documentLabel} onOpen={openReview} onNew={() => openReview(null)} />;
  }

  if (pageId === model.rulesPageId) {
    return (
      <Panel title="The reviewer follows these rules">
        <Box component="ul" sx={{ m: 0, pl: 2.5 }}>
          {(model.rules || []).map((rule) => <Typography component="li" key={rule} sx={{ mb: 1 }}>{rule}</Typography>)}
        </Box>
      </Panel>
    );
  }

  const reviewId = searchParams.get('review');
  const review = reviewId ? loadReviews().find((item) => item.id === reviewId) : undefined;

  const onReviewed = (next: SavedReview) => {
    const stored = saveReview(next);
    // The user may have moved to another page while the review was running.
    if (!mounted.current) return;
    setStorageFull(!stored);
    openReview(next.id);
  };

  return (
    <>
      {storageFull ? (
        <Alert severity="warning" sx={{ mb: 2 }}>
          This browser could not save the review. Download it before you close the page.
        </Alert>
      ) : null}
      {review ? (
        <ReviewResultView key={review.id} review={review} label={model.documentLabel} onNew={() => openReview(null)} />
      ) : (
        <ReviewForm model={model} onReviewed={onReviewed} />
      )}
    </>
  );
}
