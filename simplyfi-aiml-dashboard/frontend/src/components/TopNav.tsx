import { Menu, Moon, Sun } from 'lucide-react';
import type { DatasetMetadata, NavSection } from '../types/api';

const SECTION_TITLES: Record<NavSection, string> = {
  overview: 'Overview Dashboard',
  chat: 'AI/ML Chat Assistant',
  datasets: 'Dataset Explorer',
  preprocessing: 'Data Preprocessing',
  'model-lab': 'ML Model Lab',
  evaluation: 'Model Evaluation',
  visualization: 'Data Visualization',
  history: 'Experiment History',
  documentation: 'Algorithm Documentation',
  settings: 'Settings & Configuration',
};

interface TopNavProps {
  activeSection: NavSection;
  darkMode: boolean;
  onToggleTheme: () => void;
  onOpenMobile: () => void;
  activeDataset: DatasetMetadata | null;
  backendOnline: boolean;
}

export function TopNav({
  activeSection,
  darkMode,
  onToggleTheme,
  onOpenMobile,
  activeDataset,
  backendOnline,
}: TopNavProps) {
  return (
    <header className="sticky top-0 z-20 flex h-16 items-center justify-between border-b border-slate-200 bg-white/85 px-4 backdrop-blur-md dark:border-slate-800 dark:bg-slate-900/85 sm:px-6">
      <div className="flex items-center gap-3">
        <button
          onClick={onOpenMobile}
          className="rounded-lg p-2 text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800 lg:hidden"
          aria-label="Open navigation menu"
        >
          <Menu className="h-5 w-5" />
        </button>
        <div>
          <h1 className="text-base font-semibold text-slate-900 dark:text-white sm:text-lg">
            {SECTION_TITLES[activeSection]}
          </h1>
        </div>
      </div>

      <div className="flex items-center gap-3">
        {activeDataset && (
          <div className="hidden md:flex items-center gap-2 rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">
            <span className="h-2 w-2 rounded-full bg-indigo-500" />
            <span className="max-w-[160px] truncate">{activeDataset.name}</span>
            <span className="text-slate-400">({activeDataset.rows}×{activeDataset.columns})</span>
          </div>
        )}

        <div
          className={`hidden sm:flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium ${
            backendOnline
              ? 'bg-emerald-50 text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300'
              : 'bg-rose-50 text-rose-700 dark:bg-rose-500/15 dark:text-rose-300'
          }`}
        >
          <span
            className={`h-2 w-2 rounded-full ${
              backendOnline ? 'bg-emerald-500' : 'bg-rose-500'
            }`}
          />
          {backendOnline ? 'API Connected' : 'API Offline'}
        </div>

        <button
          onClick={onToggleTheme}
          className="flex h-9 w-9 items-center justify-center rounded-xl border border-slate-200 bg-white text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700 transition-colors"
          aria-label="Toggle color theme"
          title={darkMode ? 'Switch to light mode' : 'Switch to dark mode'}
        >
          {darkMode ? <Sun className="h-4 w-4 text-amber-400" /> : <Moon className="h-4 w-4" />}
        </button>
      </div>
    </header>
  );
}
