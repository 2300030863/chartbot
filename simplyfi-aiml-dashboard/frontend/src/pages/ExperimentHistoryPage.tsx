import { History, Search } from 'lucide-react';
import { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { ExperimentSummary } from '../types/api';

interface ExperimentHistoryPageProps {
  experiments: ExperimentSummary[];
  onSelectExperiment: (experimentId: string) => void;
}

export function ExperimentHistoryPage({
  experiments,
  onSelectExperiment,
}: ExperimentHistoryPageProps) {
  const [query, setQuery] = useState('');
  const [problemFilter, setProblemFilter] = useState<string>('all');

  const filtered = useMemo(() => {
    return experiments.filter((e) => {
      const matchesType = problemFilter === 'all' || e.problem_type === problemFilter;
      const q = query.toLowerCase();
      const matchesQuery =
        !q ||
        e.dataset_name.toLowerCase().includes(q) ||
        e.algorithm.toLowerCase().includes(q) ||
        e.id.toLowerCase().includes(q);
      return matchesType && matchesQuery;
    });
  }, [experiments, query, problemFilter]);

  const chartData = useMemo(() => {
    return filtered
      .filter((e) => e.primary_score !== null)
      .slice(0, 12)
      .map((e) => ({
        name: `${e.algorithm.replace(/_/g, ' ')} (${e.dataset_name.slice(0, 10)})`,
        score: e.primary_score,
      }));
  }, [filtered]);

  if (experiments.length === 0) {
    return (
      <div className="flex h-64 flex-col items-center justify-center rounded-2xl border border-dashed border-slate-300 bg-white p-6 text-center dark:border-slate-700 dark:bg-slate-900">
        <History className="h-8 w-8 text-slate-400" />
        <p className="mt-2 text-sm font-medium text-slate-700 dark:text-slate-300">
          No experiments recorded in SQLite yet
        </p>
        <p className="mt-1 text-xs text-slate-500">
          Train models in the ML Model Lab to build your experiment history.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
        <div className="relative flex-1 min-w-[220px]">
          <Search className="absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter by dataset, algorithm, or ID..."
            className="w-full rounded-xl border border-slate-200 bg-slate-50 pl-9 pr-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800 dark:text-white"
          />
        </div>

        <select
          value={problemFilter}
          onChange={(e) => setProblemFilter(e.target.value)}
          className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800 dark:text-white"
        >
          <option value="all">All Problem Types</option>
          <option value="classification">Classification</option>
          <option value="regression">Regression</option>
          <option value="clustering">Clustering</option>
        </select>
      </div>

      {chartData.length > 0 && (
        <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
            Experiment Score Comparison
          </h3>
          <div className="mt-4 h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.2} />
                <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="score" fill="#6366f1" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-xs uppercase text-slate-500 dark:border-slate-800 dark:text-slate-400">
                <th className="py-2.5 font-semibold">ID</th>
                <th className="py-2.5 font-semibold">Dataset</th>
                <th className="py-2.5 font-semibold">Algorithm</th>
                <th className="py-2.5 font-semibold">Problem</th>
                <th className="py-2.5 font-semibold">Metric</th>
                <th className="py-2.5 font-semibold">Duration</th>
                <th className="py-2.5 font-semibold">Date</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
              {filtered.map((exp) => (
                <tr
                  key={exp.id}
                  onClick={() => onSelectExperiment(exp.id)}
                  className="cursor-pointer hover:bg-slate-50 dark:hover:bg-slate-800/40"
                >
                  <td className="py-3 font-mono text-xs text-slate-500">
                    {exp.id.slice(0, 8)}...
                  </td>
                  <td className="py-3 font-medium text-slate-900 dark:text-white">
                    {exp.dataset_name}
                  </td>
                  <td className="py-3 text-slate-700 dark:text-slate-300">
                    {exp.algorithm.replace(/_/g, ' ')}
                  </td>
                  <td className="py-3 capitalize text-slate-600 dark:text-slate-300">
                    {exp.problem_type}
                  </td>
                  <td className="py-3 font-mono text-xs font-semibold text-indigo-600 dark:text-indigo-400">
                    {exp.primary_metric_name}:{' '}
                    {exp.primary_score !== null ? exp.primary_score.toFixed(4) : 'N/A'}
                  </td>
                  <td className="py-3 text-xs text-slate-500">
                    {exp.training_duration_ms.toFixed(1)} ms
                  </td>
                  <td className="py-3 text-xs text-slate-500">
                    {new Date(exp.created_at).toLocaleString()}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
