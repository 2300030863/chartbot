import { ShieldCheck, SunMoon } from 'lucide-react';
import type { HealthResponse } from '../types/api';

interface SettingsPageProps {
  darkMode: boolean;
  onToggleTheme: () => void;
  health: HealthResponse | null;
}

export function SettingsPage({ darkMode, onToggleTheme, health }: SettingsPageProps) {
  return (
    <div className="space-y-6 max-w-3xl">
      <div className="rounded-2xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-slate-900">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="rounded-xl bg-indigo-50 p-2.5 text-indigo-600 dark:bg-indigo-500/15 dark:text-indigo-400">
              <SunMoon className="h-5 w-5" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                Appearance Theme
              </h3>
              <p className="text-xs text-slate-500">
                Switch between light and dark SaaS dashboard themes.
              </p>
            </div>
          </div>
          <button
            onClick={onToggleTheme}
            className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500 transition-colors"
          >
            {darkMode ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
          </button>
        </div>
      </div>

      <div className="rounded-2xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-slate-900">
        <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
          Backend & Groq API Status
        </h3>
        <div className="mt-4 space-y-2.5 text-xs">
          <div className="flex justify-between rounded-xl bg-slate-50 p-3 dark:bg-slate-800/60">
            <span className="text-slate-500">FastAPI Status</span>
            <span className="font-semibold text-slate-900 dark:text-white">
              {health ? `${health.status.toUpperCase()} (${health.environment})` : 'Offline'}
            </span>
          </div>
          <div className="flex justify-between rounded-xl bg-slate-50 p-3 dark:bg-slate-800/60">
            <span className="text-slate-500">Groq AI Assistant</span>
            <span className="font-semibold text-slate-900 dark:text-white">
              {health?.groq_configured ? 'Configured via Backend Env' : 'Not Configured (Optional)'}
            </span>
          </div>
        </div>
      </div>

      <div className="rounded-2xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-slate-900">
        <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
          <ShieldCheck className="h-4 w-4 text-emerald-500" />
          Security & Architecture Guarantees
        </div>
        <ul className="mt-3 list-disc pl-5 text-xs text-slate-600 dark:text-slate-300 space-y-1.5">
          <li>CSV-only file validation with 10 MB size limit and UUID-safe disk paths.</li>
          <li>Uploaded files are never executed as code.</li>
          <li>API keys remain strictly in backend environment variables, never in frontend code.</li>
          <li>All ML experiments and dataset metadata persist locally in SQLite.</li>
        </ul>
      </div>
    </div>
  );
}
