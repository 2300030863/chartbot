import {
  AlertCircle,
  Bot,
  ChevronDown,
  ChevronUp,
  Database,
  ExternalLink,
  Loader2,
  Send,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react';
import { useEffect, useState, type ChangeEvent } from 'react';
import { CodeBlock } from '../components/CodeBlock';
import { api } from '../services/api';
import type {
  ChatMessage,
  DatasetMetadata,
  ExperimentSummary,
  RAGIndexResponse,
  RAGRetrievedChunk,
} from '../types/api';

interface ChatAssistantPageProps {
  datasets: DatasetMetadata[];
  activeDataset: DatasetMetadata | null;
  onSelectDataset: (dataset: DatasetMetadata) => void;
  onDatasetCreated: (dataset: DatasetMetadata) => void;
  experiments: ExperimentSummary[];
  initialExperimentId?: string | null;
  onNotify: (type: 'success' | 'error' | 'info', title: string, message?: string) => void;
}

interface RAGChatTurn {
  role: 'user' | 'assistant';
  content: string;
  abstained?: boolean;
  abstention_reason?: string | null;
  top_score?: number;
  retrieved?: RAGRetrievedChunk[];
}

const GENERAL_SUGGESTIONS = [
  'Explain Bias-Variance Tradeoff with a simple example.',
  'When should I use Random Forest vs Logistic Regression?',
  'Show a Pandas & Scikit-learn preprocessing pipeline example.',
  'How do Neural Networks learn using backpropagation?',
  'Explain my selected experiment results and how to improve them.',
];

const RAG_SUGGESTIONS = [
  'Is the INR 5,000 hostel registration fee at KL University refundable?',
  'What was the highest domestic and international CTC at KL University in 2024-25?',
  'How many books can a regular undergraduate student borrow from KLEF Central Library?',
  'What is the exact Wi-Fi bandwidth speed inside the Tulip Girls Hostel at KLU?',
];

function renderMessageContent(content: string) {
  const parts = content.split(/(```[\s\S]*?```)/g);
  return parts.map((part, idx) => {
    if (part.startsWith('```') && part.endsWith('```')) {
      const inner = part.slice(3, -3);
      const firstNewline = inner.indexOf('\n');
      const lang = firstNewline > -1 ? inner.slice(0, firstNewline).trim() || 'python' : 'python';
      const code = firstNewline > -1 ? inner.slice(firstNewline + 1) : inner;
      return <CodeBlock key={idx} code={code} language={lang} />;
    }
    return (
      <p key={idx} className="whitespace-pre-wrap text-sm leading-relaxed">
        {part}
      </p>
    );
  });
}

function RetrievedSourcesPanel({ chunks }: { chunks: RAGRetrievedChunk[] }) {
  const [open, setOpen] = useState(false);
  if (!chunks || chunks.length === 0) return null;

  return (
    <div className="mt-2.5 rounded-xl border border-slate-200 bg-white/80 dark:border-slate-700 dark:bg-slate-900/70">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center justify-between px-3 py-2 text-xs font-semibold text-slate-700 dark:text-slate-200"
      >
        <span>Retrieved Context ({chunks.length} source records)</span>
        {open ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
      </button>
      {open && (
        <div className="divide-y divide-slate-100 border-t border-slate-200 px-3 py-2 text-xs dark:divide-slate-800 dark:border-slate-700">
          {chunks.map((c) => (
            <div key={`${c.rank}-${c.row_id}`} className="py-2 space-y-1">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-indigo-600 dark:text-indigo-400">
                  #{c.rank} • {c.row_id} (Similarity: {c.score.toFixed(4)})
                </span>
                <div className="flex items-center gap-1.5">
                  <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-medium text-slate-700 dark:bg-slate-800 dark:text-slate-300">
                    {c.programme_applicability}
                  </span>
                  <span className="rounded-full bg-emerald-50 px-2 py-0.5 text-[10px] font-medium text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300">
                    {c.verification_status}
                  </span>
                </div>
              </div>
              {c.question && <p className="text-[11px] text-slate-500">Matched Q: {c.question}</p>}
              <p className="text-slate-700 dark:text-slate-200">{c.answer}</p>
              {c.notes && <p className="text-[11px] italic text-slate-500">Note: {c.notes}</p>}
              {c.source_url && (
                <a
                  href={c.source_url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 text-[11px] font-medium text-indigo-600 hover:underline dark:text-indigo-400"
                >
                  {c.source_name || c.source_url}
                  <ExternalLink className="h-3 w-3" />
                </a>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function ChatAssistantPage({
  datasets,
  activeDataset,
  onSelectDataset,
  onDatasetCreated,
  experiments,
  initialExperimentId,
  onNotify,
}: ChatAssistantPageProps) {
  const [mode, setMode] = useState<'rag' | 'general'>('rag');
  const [status, setStatus] = useState<{ configured: boolean; model: string | null } | null>(null);

  // General chat state
  const [generalMessages, setGeneralMessages] = useState<ChatMessage[]>([]);
  const [selectedExpId, setSelectedExpId] = useState<string>(initialExperimentId || '');

  // RAG chat state
  const [ragMessages, setRagMessages] = useState<RAGChatTurn[]>([]);
  const [ragIndexInfo, setRagIndexInfo] = useState<RAGIndexResponse | null>(null);
  const [indexing, setIndexing] = useState(false);
  const [uploadingRag, setUploadingRag] = useState(false);
  const [topK, setTopK] = useState(3);
  const [threshold, setThreshold] = useState(0.5);
  const [categoryFilter, setCategoryFilter] = useState('All');
  const [programmeFilter, setProgrammeFilter] = useState('All');

  const [input, setInput] = useState('');
  const [sending, setSending] = useState(false);

  useEffect(() => {
    if (initialExperimentId) {
      setSelectedExpId(initialExperimentId);
      setMode('general');
    }
  }, [initialExperimentId]);

  useEffect(() => {
    api.getChatStatus().then(setStatus).catch(() => setStatus(null));
  }, []);

  useEffect(() => {
    if (mode !== 'rag' || !activeDataset) {
      setRagIndexInfo(null);
      return;
    }
    let cancelled = false;
    setIndexing(true);
    api
      .buildRagIndex(activeDataset.id)
      .then((info) => {
        if (!cancelled) {
          setRagIndexInfo(info);
          setCategoryFilter('All');
          setProgrammeFilter('All');
        }
      })
      .catch((err: Error) => {
        if (!cancelled) onNotify('error', 'FAISS Index Failed', err.message);
      })
      .finally(() => {
        if (!cancelled) setIndexing(false);
      });
    return () => {
      cancelled = true;
    };
  }, [mode, activeDataset, onNotify]);

  const handleRagUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadingRag(true);
    try {
      const created = await api.uploadRagDataset(file);
      onDatasetCreated(created);
      setRagMessages([]);
      onNotify('success', 'RAG Dataset Indexed', `${created.original_filename} (${created.rows} rows)`);
    } catch (err) {
      onNotify('error', 'RAG Upload Failed', (err as Error).message);
    } finally {
      setUploadingRag(false);
      e.target.value = '';
    }
  };

  const handleSend = async (textOverride?: string) => {
    const text = (textOverride ?? input).trim();
    if (!text || sending) return;
    if (!textOverride) setInput('');

    if (mode === 'general') {
      const userMsg: ChatMessage = { role: 'user', content: text };
      const nextHistory = [...generalMessages, userMsg];
      setGeneralMessages(nextHistory);
      setSending(true);
      try {
        const res = await api.sendChat(text, generalMessages, selectedExpId || null);
        setStatus({ configured: res.configured, model: res.model ?? null });
        const assistantText = res.error ? `Error: ${res.error}` : res.reply;
        setGeneralMessages([...nextHistory, { role: 'assistant', content: assistantText }]);
      } catch (err) {
        setGeneralMessages([
          ...nextHistory,
          { role: 'assistant', content: `Request failed: ${(err as Error).message}` },
        ]);
      } finally {
        setSending(false);
      }
      return;
    }

    // RAG Mode
    if (!activeDataset) {
      onNotify('error', 'No Dataset Selected', 'Upload or select a dataset for RAG chat.');
      return;
    }
    const nextRag: RAGChatTurn[] = [...ragMessages, { role: 'user', content: text }];
    setRagMessages(nextRag);
    setSending(true);
    try {
      const res = await api.queryRag({
        dataset_id: activeDataset.id,
        question: text,
        top_k: topK,
        similarity_threshold: threshold,
        category_filter: categoryFilter === 'All' ? null : categoryFilter,
        programme_filter: programmeFilter === 'All' ? null : programmeFilter,
      });
      const reply = res.error ? `Error: ${res.error}` : res.answer;
      setRagMessages([
        ...nextRag,
        {
          role: 'assistant',
          content: reply,
          abstained: res.abstained,
          abstention_reason: res.abstention_reason,
          top_score: res.top_score,
          retrieved: res.retrieved,
        },
      ]);
    } catch (err) {
      setRagMessages([
        ...nextRag,
        { role: 'assistant', content: `Request failed: ${(err as Error).message}` },
      ]);
    } finally {
      setSending(false);
    }
  };

  return (
    <div className="flex h-[calc(100vh-8.5rem)] flex-col rounded-2xl border border-slate-200 bg-white shadow-xs dark:border-slate-800 dark:bg-slate-900">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-3 dark:border-slate-800">
        <div className="flex items-center gap-3">
          <div className="rounded-lg bg-indigo-50 p-2 text-indigo-600 dark:bg-indigo-500/15 dark:text-indigo-400">
            {mode === 'rag' ? <ShieldCheck className="h-4 w-4" /> : <Bot className="h-4 w-4" />}
          </div>
          <div>
            <div className="flex items-center gap-2">
              <div className="inline-flex rounded-xl bg-slate-100 p-0.5 dark:bg-slate-800">
                <button
                  type="button"
                  onClick={() => setMode('rag')}
                  className={`rounded-lg px-3 py-1 text-xs font-semibold transition-all ${
                    mode === 'rag'
                      ? 'bg-white text-indigo-600 shadow-xs dark:bg-slate-700 dark:text-white'
                      : 'text-slate-600 dark:text-slate-400'
                  }`}
                >
                  Dataset RAG Chat (FAISS)
                </button>
                <button
                  type="button"
                  onClick={() => setMode('general')}
                  className={`rounded-lg px-3 py-1 text-xs font-semibold transition-all ${
                    mode === 'general'
                      ? 'bg-white text-indigo-600 shadow-xs dark:bg-slate-700 dark:text-white'
                      : 'text-slate-600 dark:text-slate-400'
                  }`}
                >
                  General AI/ML Chat
                </button>
              </div>
            </div>
            <p className="mt-0.5 text-[11px] text-slate-500">
              {status === null
                ? 'Backend API offline — start FastAPI on port 8000'
                : status.configured
                  ? `Groq API Connected (${status.model})`
                  : 'Groq API key not configured (optional)'}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {mode === 'general' ? (
            <select
              value={selectedExpId}
              onChange={(e) => setSelectedExpId(e.target.value)}
              className="max-w-[220px] rounded-xl border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-800 dark:text-white"
            >
              <option value="">No experiment context</option>
              {experiments.map((exp) => (
                <option key={exp.id} value={exp.id}>
                  Context: {exp.algorithm} ({exp.dataset_name})
                </option>
              ))}
            </select>
          ) : (
            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200">
              {uploadingRag ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Upload className="h-3.5 w-3.5" />}
              Upload CSV/JSON
              <input type="file" accept=".csv,.json" className="hidden" onChange={handleRagUpload} />
            </label>
          )}

          <button
            onClick={() => (mode === 'rag' ? setRagMessages([]) : setGeneralMessages([]))}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Clear
          </button>
        </div>
      </div>

      {/* RAG Controls Strip */}
      {mode === 'rag' && (
        <div className="flex flex-wrap items-center gap-3 border-b border-slate-200 bg-slate-50/70 px-5 py-2.5 text-xs dark:border-slate-800 dark:bg-slate-800/40">
          <div className="flex items-center gap-1.5">
            <Database className="h-3.5 w-3.5 text-indigo-500" />
            <select
              value={activeDataset?.id ?? ''}
              onChange={(e) => {
                const found = datasets.find((d) => d.id === e.target.value);
                if (found) onSelectDataset(found);
              }}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs dark:border-slate-700 dark:bg-slate-800 dark:text-white"
            >
              {datasets.length === 0 && <option value="">No datasets</option>}
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.rows} rows)
                </option>
              ))}
            </select>
            {indexing && <Loader2 className="h-3.5 w-3.5 animate-spin text-indigo-500" />}
            {ragIndexInfo && !indexing && (
              <span className="text-[11px] text-emerald-600 dark:text-emerald-400">
                Indexed {ragIndexInfo.indexed_rows} chunks
              </span>
            )}
          </div>

          <label className="flex items-center gap-1.5">
            <span className="text-slate-500">Top-K: {topK}</span>
            <input
              type="range"
              min={1}
              max={8}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="w-16 accent-indigo-600"
            />
          </label>

          <label className="flex items-center gap-1.5">
            <span className="text-slate-500">Threshold: {threshold.toFixed(2)}</span>
            <input
              type="range"
              min={0.2}
              max={0.85}
              step={0.05}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="w-20 accent-indigo-600"
            />
          </label>

          {ragIndexInfo && ragIndexInfo.categories.length > 0 && (
            <select
              value={categoryFilter}
              onChange={(e) => setCategoryFilter(e.target.value)}
              className="rounded-lg border border-slate-200 bg-white px-2 py-1 text-xs dark:border-slate-700 dark:bg-slate-800 dark:text-white"
            >
              <option value="All">All Categories</option>
              {ragIndexInfo.categories.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          )}

          {ragIndexInfo && ragIndexInfo.programmes.length > 0 && (
            <select
              value={programmeFilter}
              onChange={(e) => setProgrammeFilter(e.target.value)}
              className="rounded-lg border border-slate-200 bg-white px-2 py-1 text-xs dark:border-slate-700 dark:bg-slate-800 dark:text-white"
            >
              <option value="All">All Programmes</option>
              {ragIndexInfo.programmes.map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>
          )}
        </div>
      )}

      {/* Config Notice if unconfigured */}
      {status && !status.configured && (
        <div className="mx-5 mt-3 flex items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900 dark:border-amber-900/50 dark:bg-amber-950/40 dark:text-amber-200">
          <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
          <div>
            <span className="font-semibold">GROQ_API_KEY is not set.</span> Set{' '}
            <code className="rounded bg-amber-100 px-1 dark:bg-amber-900/60">GROQ_API_KEY</code> in{' '}
            <code className="rounded bg-amber-100 px-1 dark:bg-amber-900/60">.env</code> on the
            backend to enable live LLM responses.
          </div>
        </div>
      )}

      {/* Messages */}
      <div className="flex-1 overflow-y-auto p-5 space-y-4">
        {mode === 'rag' ? (
          ragMessages.length === 0 ? (
            <div className="flex h-full flex-col items-center justify-center text-center max-w-xl mx-auto">
              <ShieldCheck className="h-8 w-8 text-indigo-500" />
              <h3 className="mt-3 text-base font-semibold text-slate-900 dark:text-white">
                Strictly Grounded Dataset RAG Assistant
              </h3>
              <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                Uses SentenceTransformers (`all-MiniLM-L6-v2`) + FAISS (`IndexFlatIP`) with a
                two-stage abstention guardrail. Refuses unsupported questions outside the dataset.
              </p>
              <div className="mt-5 flex flex-wrap justify-center gap-2">
                {RAG_SUGGESTIONS.map((q) => (
                  <button
                    key={q}
                    onClick={() => handleSend(q)}
                    className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-700 hover:border-indigo-300 hover:bg-indigo-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:border-indigo-500/40"
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            ragMessages.map((msg, i) => (
              <div
                key={i}
                className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
              >
                <div
                  className={`max-w-[85%] rounded-2xl px-4 py-3 ${
                    msg.role === 'user'
                      ? 'bg-indigo-600 text-white'
                      : 'border border-slate-200 bg-slate-50 text-slate-900 dark:border-slate-800 dark:bg-slate-800/70 dark:text-slate-100'
                  }`}
                >
                  <p className="text-sm whitespace-pre-wrap">{msg.content}</p>
                  {msg.abstained && msg.abstention_reason && (
                    <p className="mt-2 rounded-lg bg-amber-50 px-2.5 py-1 text-[11px] text-amber-800 dark:bg-amber-950/50 dark:text-amber-200">
                      Guardrail: {msg.abstention_reason}
                    </p>
                  )}
                  {msg.retrieved && <RetrievedSourcesPanel chunks={msg.retrieved} />}
                </div>
              </div>
            ))
          )
        ) : generalMessages.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center text-center max-w-xl mx-auto">
            <Sparkles className="h-8 w-8 text-indigo-500" />
            <h3 className="mt-3 text-base font-semibold text-slate-900 dark:text-white">
              Ask anything about AI, ML, Python, or your trained models
            </h3>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              Covers NumPy, Pandas, Scikit-learn, Statistics, Deep Learning, NLP, and Generative AI.
            </p>
            <div className="mt-5 flex flex-wrap justify-center gap-2">
              {GENERAL_SUGGESTIONS.map((q) => (
                <button
                  key={q}
                  onClick={() => handleSend(q)}
                  className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-700 hover:border-indigo-300 hover:bg-indigo-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:border-indigo-500/40"
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        ) : (
          generalMessages.map((msg, i) => (
            <div
              key={i}
              className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
            >
              <div
                className={`max-w-[85%] rounded-2xl px-4 py-3 ${
                  msg.role === 'user'
                    ? 'bg-indigo-600 text-white'
                    : 'border border-slate-200 bg-slate-50 text-slate-900 dark:border-slate-800 dark:bg-slate-800/70 dark:text-slate-100'
                }`}
              >
                {msg.role === 'user' ? (
                  <p className="text-sm whitespace-pre-wrap">{msg.content}</p>
                ) : (
                  renderMessageContent(msg.content)
                )}
              </div>
            </div>
          ))
        )}
        {sending && (
          <div className="flex items-center gap-2 text-xs text-slate-500">
            <Loader2 className="h-4 w-4 animate-spin text-indigo-500" />
            {mode === 'rag' ? 'Searching FAISS index & verifying grounding...' : 'Generating response...'}
          </div>
        )}
      </div>

      {/* Input */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          handleSend();
        }}
        className="flex items-center gap-2 border-t border-slate-200 p-4 dark:border-slate-800"
      >
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder={
            mode === 'rag'
              ? 'Ask a question grounded in the selected dataset...'
              : 'Ask about Scikit-learn, evaluation metrics, deep learning, or Python...'
          }
          className="flex-1 rounded-xl border border-slate-200 bg-slate-50 px-4 py-2.5 text-sm text-slate-900 focus:border-indigo-500 focus:outline-hidden dark:border-slate-700 dark:bg-slate-800 dark:text-white"
        />
        <button
          type="submit"
          disabled={sending || !input.trim()}
          className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50 transition-colors"
        >
          <Send className="h-4 w-4" />
          Send
        </button>
      </form>
    </div>
  );
}
