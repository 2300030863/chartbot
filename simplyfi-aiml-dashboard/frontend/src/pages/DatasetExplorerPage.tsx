import {
  AlertTriangle,
  Database,
  Download,
  FileSpreadsheet,
  Loader2,
  Sparkles,
  Upload,
} from 'lucide-react';
import { useEffect, useState, type ChangeEvent } from 'react';
import { api } from '../services/api';
import type { DatasetMetadata, DatasetPreviewResponse } from '../types/api';

interface DatasetExplorerPageProps {
  datasets: DatasetMetadata[];
  activeDataset: DatasetMetadata | null;
  onSelectDataset: (dataset: DatasetMetadata) => void;
  onDatasetCreated: (dataset: DatasetMetadata) => void;
  onNotify: (type: 'success' | 'error' | 'info', title: string, message?: string) => void;
}

export function DatasetExplorerPage({
  datasets,
  activeDataset,
  onSelectDataset,
  onDatasetCreated,
  onNotify,
}: DatasetExplorerPageProps) {
  const [uploading, setUploading] = useState(false);
  const [loadingPreview, setLoadingPreview] = useState(false);
  const [preview, setPreview] = useState<DatasetPreviewResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!activeDataset) {
      setPreview(null);
      return;
    }
    let cancelled = false;
    setLoadingPreview(true);
    setError(null);
    api
      .previewDataset(activeDataset.id)
      .then((res) => {
        if (!cancelled) setPreview(res);
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message);
      })
      .finally(() => {
        if (!cancelled) setLoadingPreview(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeDataset]);

  const handleFileChange = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.csv')) {
      onNotify('error', 'Invalid File Type', 'Please upload a valid .csv file.');
      e.target.value = '';
      return;
    }
    setUploading(true);
    try {
      const created = await api.uploadDataset(file);
      onDatasetCreated(created);
      onNotify('success', 'Dataset Uploaded', `${created.original_filename} (${created.rows} rows)`);
    } catch (err) {
      onNotify('error', 'Upload Failed', (err as Error).message);
    } finally {
      setUploading(false);
      e.target.value = '';
    }
  };

  const handleLoadSample = async (filename: string, label: string) => {
    setUploading(true);
    try {
      const created = await api.loadSampleDataset(filename);
      onDatasetCreated(created);
      onNotify('success', 'Sample Dataset Loaded', `${label} is ready for exploration.`);
    } catch (err) {
      onNotify('error', 'Sample Load Failed', (err as Error).message);
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Upload & Sample Loader */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <label className="lg:col-span-2 flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-slate-300 bg-white p-6 text-center hover:border-indigo-500 hover:bg-indigo-50/30 dark:border-slate-700 dark:bg-slate-900 dark:hover:border-indigo-400 dark:hover:bg-indigo-500/5 transition-all">
          {uploading ? (
            <Loader2 className="h-8 w-8 animate-spin text-indigo-600" />
          ) : (
            <Upload className="h-8 w-8 text-indigo-600 dark:text-indigo-400" />
          )}
          <p className="mt-2.5 text-sm font-semibold text-slate-900 dark:text-white">
            {uploading ? 'Processing CSV with Pandas...' : 'Click to upload a CSV dataset'}
          </p>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Validates CSV structure, missing values, duplicates, and column types (Max 10 MB)
          </p>
          <input type="file" accept=".csv" className="hidden" onChange={handleFileChange} disabled={uploading} />
        </label>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
            <Sparkles className="h-4 w-4 text-indigo-500" />
            Provided Datasets
          </div>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Load the KLU evaluation queries or knowledge base CSV directly into the explorer.
          </p>
          <div className="mt-4 space-y-2">
            <button
              onClick={() =>
                handleLoadSample(
                  'klu_evaluation_queries.csv',
                  'KLU Evaluation Queries'
                )
              }
              disabled={uploading}
              className="flex w-full items-center justify-between rounded-xl border border-slate-200 px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              <span>KLU Evaluation Queries (150 rows)</span>
              <FileSpreadsheet className="h-4 w-4 text-indigo-500" />
            </button>
            <button
              onClick={() =>
                handleLoadSample(
                  'klu_knowledge_base.csv',
                  'KLU Knowledge Base'
                )
              }
              disabled={uploading}
              className="flex w-full items-center justify-between rounded-xl border border-slate-200 px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              <span>KLU Knowledge Base (63 rows)</span>
              <FileSpreadsheet className="h-4 w-4 text-emerald-500" />
            </button>
          </div>
        </div>
      </div>

      {/* Dataset Selector */}
      {datasets.length > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-200 bg-white px-5 py-3.5 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center gap-3 flex-wrap">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Active Dataset:
            </span>
            <select
              value={activeDataset?.id ?? ''}
              onChange={(e) => {
                const found = datasets.find((d) => d.id === e.target.value);
                if (found) onSelectDataset(found);
              }}
              className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-1.5 text-sm font-medium text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-white"
            >
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.rows}×{d.columns}) {d.is_preprocessed ? '• Preprocessed' : ''}
                </option>
              ))}
            </select>
          </div>
          {activeDataset && (
            <a
              href={api.getDatasetDownloadUrl(activeDataset.id)}
              download
              className="inline-flex items-center gap-2 rounded-xl bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white hover:bg-slate-800 dark:bg-indigo-600 dark:hover:bg-indigo-500 transition-colors"
            >
              <Download className="h-3.5 w-3.5" />
              Download CSV
            </a>
          )}
        </div>
      )}

      {/* Loading / Error / Empty */}
      {loadingPreview && (
        <div className="flex h-48 items-center justify-center rounded-2xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
          <Loader2 className="h-6 w-6 animate-spin text-indigo-500" />
        </div>
      )}

      {error && (
        <div className="flex items-center gap-3 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800 dark:border-rose-900/50 dark:bg-rose-950/50 dark:text-rose-200">
          <AlertTriangle className="h-5 w-5 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {!loadingPreview && !preview && !error && (
        <div className="flex h-52 flex-col items-center justify-center rounded-2xl border border-dashed border-slate-300 bg-white p-6 text-center dark:border-slate-700 dark:bg-slate-900">
          <Database className="h-8 w-8 text-slate-400" />
          <p className="mt-2 text-sm font-medium text-slate-700 dark:text-slate-300">
            No dataset selected
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Upload a CSV file or load one of the synthetic demo datasets above.
          </p>
        </div>
      )}

      {/* Dataset Profile & Preview */}
      {preview && !loadingPreview && (
        <>
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            {[
              { label: 'Rows', value: preview.metadata.rows },
              { label: 'Columns', value: preview.metadata.columns },
              { label: 'Missing Cells', value: preview.metadata.missing_values },
              { label: 'Duplicate Rows', value: preview.metadata.duplicate_rows },
            ].map((item) => (
              <div
                key={item.label}
                className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900"
              >
                <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
                  {item.label}
                </p>
                <p className="mt-1 text-2xl font-bold text-slate-900 dark:text-white">
                  {item.value}
                </p>
              </div>
            ))}
          </div>

          {/* Column Types */}
          <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
              Column Schema & Data Types
            </h3>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
                    <th className="py-2 font-semibold">Column</th>
                    <th className="py-2 font-semibold">Category</th>
                    <th className="py-2 font-semibold">Pandas Dtype</th>
                    <th className="py-2 font-semibold">Missing</th>
                    <th className="py-2 font-semibold">Unique Values</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                  {preview.column_profiles.map((col) => (
                    <tr key={col.name}>
                      <td className="py-2 font-medium text-slate-900 dark:text-white">{col.name}</td>
                      <td className="py-2">
                        <span
                          className={`inline-flex rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                            col.kind === 'numeric'
                              ? 'bg-indigo-50 text-indigo-700 dark:bg-indigo-500/15 dark:text-indigo-300'
                              : 'bg-amber-50 text-amber-700 dark:bg-amber-500/15 dark:text-amber-300'
                          }`}
                        >
                          {col.kind}
                        </span>
                      </td>
                      <td className="py-2 font-mono text-slate-500">{col.dtype}</td>
                      <td className="py-2">{col.missing_count}</td>
                      <td className="py-2">{col.unique_count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Statistical Summary */}
          <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
              Statistical Summary (`df.describe(include="all")`)
            </h3>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800 dark:text-slate-400">
                    <th className="py-2 pr-4 font-semibold">Metric</th>
                    {Object.keys(preview.statistical_summary).map((col) => (
                      <th key={col} className="py-2 pr-4 font-semibold">
                        {col}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                  {['count', 'mean', 'std', 'min', '50%', 'max', 'top', 'freq'].map((stat) => (
                    <tr key={stat}>
                      <td className="py-2 pr-4 font-mono font-semibold text-slate-600 dark:text-slate-300">
                        {stat}
                      </td>
                      {Object.keys(preview.statistical_summary).map((col) => {
                        const val = preview.statistical_summary[col]?.[stat];
                        return (
                          <td key={col} className="py-2 pr-4 font-mono text-slate-600 dark:text-slate-300">
                            {val !== null && val !== undefined ? String(val) : '—'}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Outlier & Correlation Analysis */}
          {(Object.keys(preview.outliers ?? {}).length > 0 ||
            Object.keys(preview.correlation_matrix ?? {}).length > 0) && (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              {Object.keys(preview.outliers ?? {}).length > 0 && (
                <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
                  <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                    Outlier Detection (1.5 × IQR Method)
                  </h3>
                  <div className="mt-3 space-y-2">
                    {Object.entries(preview.outliers ?? {}).map(([col, count]) => (
                      <div
                        key={col}
                        className="flex items-center justify-between rounded-xl bg-slate-50 px-3 py-2 text-xs dark:bg-slate-800/60"
                      >
                        <span className="font-medium text-slate-700 dark:text-slate-200">{col}</span>
                        <span
                          className={`font-mono font-semibold ${
                            count > 0 ? 'text-amber-600 dark:text-amber-400' : 'text-emerald-600 dark:text-emerald-400'
                          }`}
                        >
                          {count} outlier(s)
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {Object.keys(preview.correlation_matrix ?? {}).length > 0 && (
                <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
                  <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                    Pearson Correlation Matrix
                  </h3>
                  <div className="mt-3 overflow-x-auto">
                    <table className="w-full text-left text-[11px]">
                      <thead>
                        <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
                          <th className="py-1.5 pr-2">Feature</th>
                          {Object.keys(preview.correlation_matrix ?? {}).map((c) => (
                            <th key={c} className="py-1.5 px-2 font-semibold">
                              {c}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60">
                        {Object.entries(preview.correlation_matrix ?? {}).map(([rCol, vals]) => (
                          <tr key={rCol}>
                            <td className="py-1.5 pr-2 font-semibold text-slate-700 dark:text-slate-200">
                              {rCol}
                            </td>
                            {Object.keys(preview.correlation_matrix ?? {}).map((cCol) => (
                              <td key={cCol} className="py-1.5 px-2 font-mono">
                                {vals[cCol] !== null && vals[cCol] !== undefined
                                  ? Number(vals[cCol]).toFixed(2)
                                  : '—'}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Data Preview Table */}
          <div className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
              Dataset Preview (First {preview.preview_rows.length} rows)
            </h3>
            <div className="mt-3 overflow-x-auto max-h-96">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-slate-50 dark:bg-slate-800">
                  <tr>
                    {preview.column_profiles.map((col) => (
                      <th key={col.name} className="px-3 py-2 font-semibold text-slate-700 dark:text-slate-200">
                        {col.name}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                  {preview.preview_rows.map((row, idx) => (
                    <tr key={idx} className="hover:bg-slate-50 dark:hover:bg-slate-800/30">
                      {preview.column_profiles.map((col) => (
                        <td key={col.name} className="px-3 py-2 whitespace-nowrap text-slate-600 dark:text-slate-300">
                          {row[col.name] !== null && row[col.name] !== undefined ? (
                            String(row[col.name])
                          ) : (
                            <span className="italic text-rose-500">null</span>
                          )}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
