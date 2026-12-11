import { BarChart3, Loader2 } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../services/api';
import type { DatasetMetadata, DatasetPreviewResponse } from '../types/api';

interface VisualizationPageProps {
  datasets: DatasetMetadata[];
  activeDataset: DatasetMetadata | null;
  onSelectDataset: (dataset: DatasetMetadata) => void;
}

export function VisualizationPage({
  datasets,
  activeDataset,
  onSelectDataset,
}: VisualizationPageProps) {
  const [preview, setPreview] = useState<DatasetPreviewResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [chartType, setChartType] = useState<'histogram' | 'scatter' | 'categorical'>('histogram');
  const [colX, setColX] = useState<string>('');
  const [colY, setColY] = useState<string>('');

  useEffect(() => {
    if (!activeDataset) return;
    setLoading(true);
    api
      .previewDataset(activeDataset.id)
      .then((res) => {
        setPreview(res);
        setColX(res.metadata.numeric_columns[0] || res.metadata.categorical_columns[0] || '');
        setColY(res.metadata.numeric_columns[1] || res.metadata.numeric_columns[0] || '');
      })
      .finally(() => setLoading(false));
  }, [activeDataset]);

  const histogramData = useMemo(() => {
    if (!preview || !colX) return [];
    const values = preview.preview_rows
      .map((r) => Number(r[colX]))
      .filter((v) => !Number.isNaN(v));
    if (values.length === 0) return [];
    const min = Math.min(...values);
    const max = Math.max(...values);
    const bins = 8;
    const step = (max - min) / bins || 1;
    const counts = Array.from({ length: bins }, (_, i) => ({
      range: `${(min + i * step).toFixed(1)}-${(min + (i + 1) * step).toFixed(1)}`,
      count: 0,
    }));
    for (const v of values) {
      const idx = Math.min(bins - 1, Math.floor((v - min) / step));
      counts[idx].count += 1;
    }
    return counts;
  }, [preview, colX]);

  const scatterData = useMemo(() => {
    if (!preview || !colX || !colY) return [];
    return preview.preview_rows
      .map((r) => ({ x: Number(r[colX]), y: Number(r[colY]) }))
      .filter((p) => !Number.isNaN(p.x) && !Number.isNaN(p.y));
  }, [preview, colX, colY]);

  const categoricalData = useMemo(() => {
    if (!preview || !colX) return [];
    const counts: Record<string, number> = {};
    for (const r of preview.preview_rows) {
      const k = String(r[colX] ?? 'null');
      counts[k] = (counts[k] || 0) + 1;
    }
    return Object.entries(counts).map(([category, count]) => ({ category, count }));
  }, [preview, colX]);

  if (!activeDataset) {
    return (
      <div className="flex h-64 flex-col items-center justify-center rounded-2xl border border-dashed border-slate-300 bg-white p-6 text-center dark:border-slate-700 dark:bg-slate-900">
        <BarChart3 className="h-8 w-8 text-slate-400" />
        <p className="mt-2 text-sm font-medium text-slate-700 dark:text-slate-300">
          Select a dataset to visualize
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-4 rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
        <select
          value={activeDataset.id}
          onChange={(e) => {
            const found = datasets.find((d) => d.id === e.target.value);
            if (found) onSelectDataset(found);
          }}
          className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800 dark:text-white"
        >
          {datasets.map((d) => (
            <option key={d.id} value={d.id}>
              {d.name}
            </option>
          ))}
        </select>

        <select
          value={chartType}
          onChange={(e) => setChartType(e.target.value as typeof chartType)}
          className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800 dark:text-white"
        >
          <option value="histogram">Numeric Distribution (Histogram)</option>
          <option value="scatter">2D Scatter Plot</option>
          <option value="categorical">Category Frequency Bar Chart</option>
        </select>

        <select
          value={colX}
          onChange={(e) => setColX(e.target.value)}
          className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800 dark:text-white"
        >
          {(chartType === 'categorical'
            ? [...activeDataset.categorical_columns, ...activeDataset.numeric_columns]
            : activeDataset.numeric_columns
          ).map((c) => (
            <option key={c} value={c}>
              X: {c}
            </option>
          ))}
        </select>

        {chartType === 'scatter' && (
          <select
            value={colY}
            onChange={(e) => setColY(e.target.value)}
            className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800 dark:text-white"
          >
            {activeDataset.numeric_columns.map((c) => (
              <option key={c} value={c}>
                Y: {c}
              </option>
            ))}
          </select>
        )}
      </div>

      <div className="rounded-2xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-slate-900">
        {loading ? (
          <div className="flex h-72 items-center justify-center">
            <Loader2 className="h-6 w-6 animate-spin text-indigo-500" />
          </div>
        ) : (
          <div className="h-80">
            {chartType === 'histogram' && (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={histogramData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.2} />
                  <XAxis dataKey="range" tick={{ fontSize: 11 }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#6366f1" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
            {chartType === 'scatter' && (
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart>
                  <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.2} />
                  <XAxis type="number" dataKey="x" name={colX} tick={{ fontSize: 11 }} />
                  <YAxis type="number" dataKey="y" name={colY} tick={{ fontSize: 11 }} />
                  <Tooltip cursor={{ strokeDasharray: '3 3' }} />
                  <Scatter data={scatterData} fill="#10b981" />
                </ScatterChart>
              </ResponsiveContainer>
            )}
            {chartType === 'categorical' && (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={categoricalData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.2} />
                  <XAxis dataKey="category" tick={{ fontSize: 11 }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#8b5cf6" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
