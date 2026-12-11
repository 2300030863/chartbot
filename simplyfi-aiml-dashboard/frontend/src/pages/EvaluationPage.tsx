import { Activity, Bot, Loader2 } from 'lucide-react';
import { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../services/api';
import type { EvaluationResponse, ExperimentSummary } from '../types/api';

interface EvaluationPageProps {
  experiments: ExperimentSummary[];
  selectedExperimentId: string | null;
  onSelectExperiment: (id: string) => void;
  onAskAI: (experimentId: string) => void;
}

export function EvaluationPage({
  experiments,
  selectedExperimentId,
  onSelectExperiment,
  onAskAI,
}: EvaluationPageProps) {
  const [evaluation, setEvaluation] = useState<EvaluationResponse | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!selectedExperimentId) {
      setEvaluation(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    api
      .evaluateModel(selectedExperimentId)
      .then((res) => {
        if (!cancelled) setEvaluation(res);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedExperimentId]);

  if (experiments.length === 0) {
    return (
      <div className="flex h-64 flex-col items-center justify-center rounded-2xl border border-dashed border-slate-300 bg-white p-6 text-center dark:border-slate-700 dark:bg-slate-900">
        <Activity className="h-8 w-8 text-slate-400" />
        <p className="mt-2 text-sm font-medium text-slate-700 dark:text-slate-300">
          No trained models to evaluate yet
        </p>
        <p className="mt-1 text-xs text-slate-500">
          Train a model in the ML Model Lab to inspect real evaluation metrics and charts.
        </p>
      </div>
    );
  }

  const m = (evaluation?.metrics ?? {}) as Record<string, unknown>;
  const featureImportances = m.feature_importances as
    | Array<{ feature: string; importance: number }>
    | undefined;

  return (
    <div className="space-y-6">
      {/* Selector Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-200 bg-white px-5 py-3.5 dark:border-slate-800 dark:bg-slate-900">
        <div className="flex items-center gap-3 flex-wrap">
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Experiment:
          </span>
          <select
            value={selectedExperimentId ?? ''}
            onChange={(e) => onSelectExperiment(e.target.value)}
            className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-1.5 text-sm font-medium text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-white"
          >
            {experiments.map((exp) => (
              <option key={exp.id} value={exp.id}>
                {exp.algorithm.replace(/_/g, ' ')} • {exp.dataset_name} ({exp.primary_metric_name}:{' '}
                {exp.primary_score !== null ? exp.primary_score.toFixed(4) : 'N/A'})
              </option>
            ))}
          </select>
        </div>

        {evaluation && (
          <button
            onClick={() => onAskAI(evaluation.experiment_id)}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-500 transition-colors"
          >
            <Bot className="h-3.5 w-3.5" />
            Explain Results with AI
          </button>
        )}
      </div>

      {loading && (
        <div className="flex h-48 items-center justify-center rounded-2xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
          <Loader2 className="h-6 w-6 animate-spin text-indigo-500" />
        </div>
      )}

      {evaluation && !loading && (
        <>
          {/* Classification Metrics */}
          {evaluation.problem_type === 'classification' && (
            <>
              <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
                {[
                  { label: 'Accuracy', value: `${((m.accuracy as number) * 100).toFixed(2)}%` },
                  { label: 'Precision (W)', value: `${((m.precision as number) * 100).toFixed(2)}%` },
                  { label: 'Recall (W)', value: `${((m.recall as number) * 100).toFixed(2)}%` },
                  { label: 'F1-Score (W)', value: `${((m.f1_score as number) * 100).toFixed(2)}%` },
                  {
                    label: 'ROC-AUC',
                    value:
                      m.roc_auc !== null && m.roc_auc !== undefined
                        ? Number(m.roc_auc).toFixed(4)
                        : 'N/A',
                  },
                  {
                    label: `CV (${m.cv_folds ?? 5}-Fold)`,
                    value:
                      m.cv_mean !== null && m.cv_mean !== undefined
                        ? `${(Number(m.cv_mean) * 100).toFixed(1)}%`
                        : 'N/A',
                  },
                ].map((kpi) => (
                  <div
                    key={kpi.label}
                    className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900"
                  >
                    <p className="text-xs font-medium text-slate-500">{kpi.label}</p>
                    <p className="mt-1 text-xl font-bold text-indigo-600 dark:text-indigo-400">
                      {kpi.value}
                    </p>
                  </div>
                ))}
              </div>

              <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                {/* Confusion Matrix */}
                <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
                  <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                    Confusion Matrix
                  </h3>
                  <div className="mt-4 overflow-x-auto">
                    <table className="w-full text-center text-xs">
                      <thead>
                        <tr>
                          <th className="p-2 text-left text-slate-400">Actual \ Pred</th>
                          {((m.labels as string[]) ?? []).map((lbl) => (
                            <th key={lbl} className="p-2 font-semibold text-slate-700 dark:text-slate-200">
                              {lbl}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {((m.confusion_matrix as number[][]) ?? []).map((row, rIdx) => (
                          <tr key={rIdx}>
                            <td className="p-2 text-left font-semibold text-slate-700 dark:text-slate-200">
                              {((m.labels as string[]) ?? [])[rIdx] ?? `Class ${rIdx}`}
                            </td>
                            {row.map((val, cIdx) => (
                              <td
                                key={cIdx}
                                className={`p-3 font-mono font-bold rounded-lg border border-white dark:border-slate-900 ${
                                  rIdx === cIdx
                                    ? 'bg-emerald-100 text-emerald-900 dark:bg-emerald-500/25 dark:text-emerald-200'
                                    : 'bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300'
                                }`}
                              >
                                {val}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Classification Report */}
                <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
                  <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                    Classification Report
                  </h3>
                  <div className="mt-3 overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead>
                        <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
                          <th className="py-2">Class / Avg</th>
                          <th className="py-2">Precision</th>
                          <th className="py-2">Recall</th>
                          <th className="py-2">F1-Score</th>
                          <th className="py-2">Support</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60">
                        {Object.entries(
                          (m.classification_report as Record<string, Record<string, number>>) ?? {}
                        )
                          .filter(([k]) => k !== 'accuracy')
                          .map(([label, vals]) => (
                            <tr key={label}>
                              <td className="py-2 font-semibold text-slate-800 dark:text-slate-200">
                                {label}
                              </td>
                              <td className="py-2 font-mono">{vals.precision?.toFixed(3)}</td>
                              <td className="py-2 font-mono">{vals.recall?.toFixed(3)}</td>
                              <td className="py-2 font-mono">{vals['f1-score']?.toFixed(3)}</td>
                              <td className="py-2 font-mono">{vals.support}</td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            </>
          )}

          {/* Regression Metrics */}
          {evaluation.problem_type === 'regression' && (
            <>
              <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
                {[
                  { label: 'MAE', value: (m.mae as number)?.toFixed(4) },
                  { label: 'MSE', value: (m.mse as number)?.toFixed(4) },
                  { label: 'RMSE', value: (m.rmse as number)?.toFixed(4) },
                  { label: 'R² Score', value: (m.r2_score as number)?.toFixed(4) },
                ].map((kpi) => (
                  <div
                    key={kpi.label}
                    className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900"
                  >
                    <p className="text-xs font-medium text-slate-500">{kpi.label}</p>
                    <p className="mt-1 text-2xl font-bold text-indigo-600 dark:text-indigo-400">
                      {kpi.value}
                    </p>
                  </div>
                ))}
              </div>

              <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
                <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                  Actual vs Predicted Values (Test Set)
                </h3>
                <div className="mt-4 h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={(m.actual_vs_predicted as unknown[]) ?? []}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.2} />
                      <XAxis dataKey="sample" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend />
                      <Line type="monotone" dataKey="actual" stroke="#6366f1" strokeWidth={2} />
                      <Line type="monotone" dataKey="predicted" stroke="#10b981" strokeWidth={2} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </>
          )}

          {/* Clustering Metrics */}
          {evaluation.problem_type === 'clustering' && (
            <>
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                <div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
                  <p className="text-xs font-medium text-slate-500">Silhouette Score</p>
                  <p className="mt-1 text-2xl font-bold text-indigo-600 dark:text-indigo-400">
                    {m.silhouette_score !== null && m.silhouette_score !== undefined
                      ? Number(m.silhouette_score).toFixed(4)
                      : 'N/A'}
                  </p>
                </div>
                <div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
                  <p className="text-xs font-medium text-slate-500">Inertia (WCSS)</p>
                  <p className="mt-1 text-2xl font-bold text-slate-900 dark:text-white">
                    {Number(m.inertia ?? 0).toFixed(2)}
                  </p>
                </div>
                <div className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
                  <p className="text-xs font-medium text-slate-500">Clusters (K)</p>
                  <p className="mt-1 text-2xl font-bold text-slate-900 dark:text-white">
                    {String(m.n_clusters ?? '—')}
                  </p>
                </div>
              </div>

              <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
                  <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                    Cluster Distribution
                  </h3>
                  <div className="mt-4 h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={(m.cluster_distribution as unknown[]) ?? []}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.2} />
                        <XAxis dataKey="cluster" tick={{ fontSize: 11 }} />
                        <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                        <Tooltip />
                        <Bar dataKey="count" fill="#6366f1" radius={[6, 6, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
                  <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                    2D PCA Cluster Projection
                  </h3>
                  <div className="mt-4 h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <ScatterChart>
                        <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.2} />
                        <XAxis type="number" dataKey="x" name="PC1" tick={{ fontSize: 11 }} />
                        <YAxis type="number" dataKey="y" name="PC2" tick={{ fontSize: 11 }} />
                        <Tooltip cursor={{ strokeDasharray: '3 3' }} />
                        <Scatter
                          name="Samples"
                          data={(m.cluster_scatter as unknown[]) ?? []}
                          fill="#8b5cf6"
                        />
                      </ScatterChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>
            </>
          )}

          {/* Feature Importances */}
          {featureImportances && featureImportances.length > 0 && (
            <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
              <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                Feature Importance / Coefficient Magnitude
              </h3>
              <div className="mt-4 h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={featureImportances} layout="vertical">
                    <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.2} />
                    <XAxis type="number" tick={{ fontSize: 11 }} />
                    <YAxis type="category" dataKey="feature" width={140} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Bar dataKey="importance" fill="#10b981" radius={[0, 6, 6, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
