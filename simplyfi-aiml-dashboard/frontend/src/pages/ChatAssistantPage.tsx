import { AlertCircle, Bot, Loader2, Send, Sparkles, Trash2 } from 'lucide-react';
import { useEffect, useState } from 'react';
import { CodeBlock } from '../components/CodeBlock';
import { api } from '../services/api';
import type { ChatMessage, ExperimentSummary } from '../types/api';

interface ChatAssistantPageProps {
  experiments: ExperimentSummary[];
  initialExperimentId?: string | null;
}

const SUGGESTED_QUESTIONS = [
  'Explain Bias-Variance Tradeoff with a simple example.',
  'When should I use Random Forest vs Logistic Regression?',
  'Show a Pandas & Scikit-learn preprocessing pipeline example.',
  'How do Neural Networks learn using backpropagation?',
  'Explain my selected experiment results and how to improve them.',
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

export function ChatAssistantPage({
  experiments,
  initialExperimentId,
}: ChatAssistantPageProps) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [sending, setSending] = useState(false);
  const [status, setStatus] = useState<{ configured: boolean; model: string | null } | null>(null);
  const [selectedExpId, setSelectedExpId] = useState<string>(initialExperimentId || '');

  useEffect(() => {
    if (initialExperimentId) setSelectedExpId(initialExperimentId);
  }, [initialExperimentId]);

  useEffect(() => {
    api.getChatStatus().then(setStatus).catch(() => setStatus(null));
  }, []);

  const handleSend = async (textOverride?: string) => {
    const text = (textOverride ?? input).trim();
    if (!text || sending) return;

    const userMsg: ChatMessage = { role: 'user', content: text };
    const nextHistory = [...messages, userMsg];
    setMessages(nextHistory);
    if (!textOverride) setInput('');
    setSending(true);

    try {
      const res = await api.sendChat(text, messages, selectedExpId || null);
      setStatus({ configured: res.configured, model: res.model ?? null });
      const assistantText = res.error ? `Error: ${res.error}` : res.reply;
      setMessages([...nextHistory, { role: 'assistant', content: assistantText }]);
    } catch (err) {
      setMessages([
        ...nextHistory,
        { role: 'assistant', content: `Request failed: ${(err as Error).message}` },
      ]);
    } finally {
      setSending(false);
    }
  };

  return (
    <div className="flex h-[calc(100vh-8.5rem)] flex-col rounded-2xl border border-slate-200 bg-white shadow-xs dark:border-slate-800 dark:bg-slate-900">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-3.5 dark:border-slate-800">
        <div className="flex items-center gap-2.5">
          <div className="rounded-lg bg-indigo-50 p-2 text-indigo-600 dark:bg-indigo-500/15 dark:text-indigo-400">
            <Bot className="h-4 w-4" />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
              SimplyFI AI/ML Assistant
            </h2>
            <p className="text-[11px] text-slate-500">
              {status?.configured
                ? `Groq API Connected (${status.model})`
                : 'Groq API key not configured (optional)'}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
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

          <button
            onClick={() => setMessages([])}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Clear
          </button>
        </div>
      </div>

      {/* Config Notice if unconfigured */}
      {status && !status.configured && (
        <div className="mx-5 mt-4 flex items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900 dark:border-amber-900/50 dark:bg-amber-950/40 dark:text-amber-200">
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
        {messages.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center text-center max-w-xl mx-auto">
            <Sparkles className="h-8 w-8 text-indigo-500" />
            <h3 className="mt-3 text-base font-semibold text-slate-900 dark:text-white">
              Ask anything about AI, ML, Python, or your trained models
            </h3>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              Covers NumPy, Pandas, Scikit-learn, Statistics, Deep Learning, NLP, and Generative AI.
            </p>
            <div className="mt-5 flex flex-wrap justify-center gap-2">
              {SUGGESTED_QUESTIONS.map((q) => (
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
          messages.map((msg, i) => (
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
            Generating response...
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
          placeholder="Ask about Scikit-learn, evaluation metrics, deep learning, or Python..."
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
