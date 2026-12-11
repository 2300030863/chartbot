import {
  Activity,
  ArrowRight,
  Bot,
  Clock,
  Cpu,
  Database,
  RefreshCw,
  Trophy,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { NavSection, OverviewStatsResponse } from '../types/api';

interface OverviewPageProps {
  overview: OverviewStatsResponse | null;
  loading: boolean;
  onRefresh: () => void;
  onNavigate: (section: NavSection) => void;
  onSelectExperiment: (experimentId: string) => void;
}

export function OverviewPage({
  overview,
  loading,
  onRefresh,
  onNavigate,
  onSelectExperiment,
}: OverviewPageProps) {
  if (loading && !overview) {
    return (
      <div className="flex h-64 items-center justify-center">
        <div className="flex items-center gap-3 text-slate-500 dark:text-slate-400">
          <RefreshCw className="h-5 w-5 animate-spin text-indigo-500" />
          <span className="text-sm font-medium">Loading live platform telemetry...</span>
        </div>
      </div>
    );
  }

  const stats = overview ?? {
    total_datasets: 0,
    total_experiments: 0,
    best_model_accuracy: null,
    best_model_name: null,
    avg_training_duration_ms: null,
    recent_experiments: [],
    dataset_activity: [],
    model_comparison: [],
  };

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="flex flex-col gap-4 rounded-2xl border border-slate-200 bg-gradient-to-r from-indigo-600 via-indigo-600 to-violet-600 p-6 text-white shadow-sm sm:flex-row sm:items-center sm:justify-between dark:border-slate-800">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-indigo-100">
            SimplyFI Softech India Pvt. Ltd. • AI/ML Internship Project
          </p>
          <h2 className="mt-1 text-2xl font-bold tracking-tight">
            Interactive AI/ML Intelligence Platform
          </h2>
          <p className="mt-1 text-sm text-indigo-100/90 max-w-2xl">
            Upload CSV datasets, run Pandas preprocessing pipelines, train real Scikit-learn models,
            evaluate metrics, and inspect SQLite-persisted experiments.
          </p>
        </div>
        <div className="flex flex-wrap gap-2.5">
          <button
            onClick={() => onNavigate('datasets')}
            className="inline-flex items-center gap-2 rounded-xl bg-white px-4 py-2.5 text-sm font-semibold text-indigo-700 shadow-xs hover:bg-indigo-50 transition-colors"
          >
            <Database className="h-4 w-4" />
            Upload Dataset
          </button>
          <button
            onClick={onRefresh}
            className="inline-flex items-center gap-2 rounded-xl bg-white/15 px-3.5 py-2.5 text-sm font-medium text-white hover:bg-white/25 transition-colors"
            title="Refresh metrics"
          >
            <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Datasets Processed
            </span>
            <div className="rounded-lg bg-indigo-50 p-2 text-indigo-600 dark:bg-indigo-500/15 dark:text-indigo-400">
              <Database className="h-4 w-4" />
            </div>
          </div>
          <p className="mt-3 text-3xl font-bold text-slate-900 dark:text-white">
            {stats.total_datasets}
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Uploaded & preprocessed CSVs
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              ML Experiments
            </span>
            <div className="rounded-lg bg-violet-50 p-2 text-violet-600 dark:bg-violet-500/15 dark:text-violet-400">
              <Cpu className="h-4 w-4" />
            </div>
          </div>
          <p className="mt-3 text-3xl font-bold text-slate-900 dark:text-white">
            {stats.total_experiments}
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Saved in SQLite history
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Best Model Accuracy
            </span>
            <div className="rounded-lg bg-emerald-50 p-2 text-emerald-600 dark:bg-emerald-500/15 dark:text-emerald-400">
              <Trophy className="h-4 w-4" />
            </div>
          </div>
          <p className="mt-3 text-3xl font-bold text-slate-900 dark:text-white">
            {stats.best_model_accuracy !== null
              ? `${(stats.best_model_accuracy * 100).toFixed(1)}%`
              : '—'}
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400 truncate">
            {stats.best_model_name ?? 'Train a classifier to measure'}
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Avg Training Time
            </span>
            <div className="rounded-lg bg-amber-50 p-2 text-amber-600 dark:bg-amber-500/15 dark:text-amber-400">
              <Clock className="h-4 w-4" />
            </div>
          </div>
          <p className="mt-3 text-3xl font-bold text-slate-900 dark:text-white">
            {stats.avg_training_duration_ms !== null
              ? `${stats.avg_training_duration_ms.toFixed(1)} ms`
              : '—'}
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Actual wall-clock fit + eval
          </p>
        </div>
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-slate-900">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
            Dataset & Experiment Activity
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            Daily datasets processed and models trained
          </p>
          <div className="mt-4 h-64">
            {stats.dataset_activity.length === 0 ? (
              <div className="flex h-full items-center justify-center rounded-xl border border-dashed border-slate-200 text-xs text-slate-400 dark:border-slate-800">
                No activity recorded yet. Upload a dataset to begin.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={stats.dataset_activity}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.2} />
                  <XAxis dataKey="date" tick={{ fontSize: 11 }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Area
                    type="monotone"
                    dataKey="datasets"
                    name="Datasets"
                    stroke="#6366f1"
                    fill="#6366f1"
                    fillOpacity={0.2}
                  />
                  <Area
                    type="monotone"
                    dataKey="experiments"
                    name="Experiments"
                    stroke="#10b981"
                    fill="#10b981"
                    fillOpacity={0.2}
                  />
                </AreaChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-slate-900">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
            Model Performance Comparison
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            Average primary evaluation score across trained algorithms
          </p>
          <div className="mt-4 h-64">
            {stats.model_comparison.length === 0 ? (
              <div className="flex h-full items-center justify-center rounded-xl border border-dashed border-slate-200 text-xs text-slate-400 dark:border-slate-800">
                Train at least one ML model to compare performance.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={stats.model_comparison}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.2} />
                  <XAxis dataKey="model" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="avg_score" name="Avg Score" fill="#6366f1" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>
      </div>

      {/* Quick Actions & Recent Experiments */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-slate-900">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-white">Quick Actions</h3>
          <div className="mt-4 space-y-2.5">
            {[
              {
                label: 'Explore & Upload CSV',
                desc: 'Inspect columns, nulls & summary stats',
                section: 'datasets' as NavSection,
                icon: Database,
              },
              {
                label: 'Preprocess & Scale Data',
                desc: 'Impute, encode, scale & split',
                section: 'preprocessing' as NavSection,
                icon: Activity,
              },
              {
                label: 'Train ML Model',
                desc: '7 Scikit-learn algorithms',
                section: 'model-lab' as NavSection,
                icon: Cpu,
              },
              {
                label: 'Ask AI/ML Assistant',
                desc: 'Explain concepts & model results',
                section: 'chat' as NavSection,
                icon: Bot,
              },
            ].map((action) => {
              const Icon = action.icon;
              return (
                <button
                  key={action.section}
                  onClick={() => onNavigate(action.section)}
                  className="flex w-full items-center justify-between rounded-xl border border-slate-200 p-3 text-left hover:border-indigo-300 hover:bg-indigo-50/50 dark:border-slate-800 dark:hover:border-indigo-500/40 dark:hover:bg-indigo-500/10 transition-all"
                >
                  <div className="flex items-center gap-3">
                    <div className="rounded-lg bg-slate-100 p-2 text-slate-700 dark:bg-slate-800 dark:text-slate-300">
                      <Icon className="h-4 w-4" />
                    </div>
                    <div>
                      <p className="text-sm font-medium text-slate-900 dark:text-white">
                        {action.label}
                      </p>
                      <p className="text-xs text-slate-500 dark:text-slate-400">{action.desc}</p>
                    </div>
                  </div>
                  <ArrowRight className="h-4 w-4 text-slate-400" />
                </button>
              );
            })}
          </div>
        </div>

        <div className="lg:col-span-2 rounded-2xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
              Recent Experiments
            </h3>
            <button
              onClick={() => onNavigate('history')}
              className="text-xs font-medium text-indigo-600 hover:underline dark:text-indigo-400"
            >
              View all
            </button>
          </div>
          {stats.recent_experiments.length === 0 ? (
            <div className="mt-4 flex h-48 items-center justify-center rounded-xl border border-dashed border-slate-200 text-xs text-slate-400 dark:border-slate-800">
              No experiments yet. Train a model in the ML Model Lab to see results here.
            </div>
          ) : (
            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead>
                  <tr className="border-b border-slate-200 text-xs uppercase text-slate-500 dark:border-slate-800 dark:text-slate-400">
                    <th className="pb-2.5 font-semibold">Dataset</th>
                    <th className="pb-2.5 font-semibold">Algorithm</th>
                    <th className="pb-2.5 font-semibold">Type</th>
                    <th className="pb-2.5 font-semibold">Primary Score</th>
                    <th className="pb-2.5 font-semibold">Duration</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                  {stats.recent_experiments.map((exp) => (
                    <tr
                      key={exp.id}
                      onClick={() => onSelectExperiment(exp.id)}
                      className="cursor-pointer hover:bg-slate-50 dark:hover:bg-slate-800/40"
                    >
                      <td className="py-2.5 font-medium text-slate-900 dark:text-white">
                        {exp.dataset_name}
                      </td>
                      <td className="py-2.5 text-slate-600 dark:text-slate-300">
                        {exp.algorithm.replace(/_/g, ' ')}
                      </td>
                      <td className="py-2.5 capitalize text-slate-600 dark:text-slate-300">
                        {exp.problem_type}
                      </td>
                      <td className="py-2.5 font-mono text-xs font-semibold text-indigo-600 dark:text-indigo-400">
                        {exp.primary_metric_name}:{' '}
                        {exp.primary_score !== null ? exp.primary_score.toFixed(4) : 'N/A'}
                      </td>
                      <td className="py-2.5 text-xs text-slate-500">
                        {exp.training_duration_ms.toFixed(1)} ms
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
