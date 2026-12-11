import { ArrowRight, CheckCircle2, Loader2, SlidersHorizontal } from 'lucide-react';
import { useState } from 'react';
import { api } from '../services/api';
import type { DatasetMetadata, PreprocessRequest, PreprocessResponse } from '../types/api';

interface PreprocessingPageProps {
  datasets: DatasetMetadata[];
  activeDataset: DatasetMetadata | null;
  onSelectDataset: (dataset: DatasetMetadata) => void;
  onDatasetCreated: (dataset: DatasetMetadata) => void;
  onNotify: (type: 'success' | 'error' | 'info', title: string, message?: string) => void;
}

export function PreprocessingPage({
  datasets,
  activeDataset,
  onSelectDataset,
  onDatasetCreated,
  onNotify,
}: PreprocessingPageProps) {
  const [missingStrategy, setMissingStrategy] =
    useState<PreprocessRequest['missing_strategy']>('mean');
  const [removeDuplicates, setRemoveDuplicates] = useState(true);
  const [scaling, setScaling] = useState<PreprocessRequest['scaling']>('standard');
  const [encoding, setEncoding] = useState<PreprocessRequest['encoding']>('onehot');
  const [targetColumn, setTargetColumn] = useState<string>('');
  const [testSize, setTestSize] = useState<number>(0.2);
  const [randomState, setRandomState] = useState<number>(42);
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<PreprocessResponse | null>(null);

  if (!activeDataset) {
    return (
      <div className="flex h-64 flex-col items-center justify-center rounded-2xl border border-dashed border-slate-300 bg-white p-6 text-center dark:border-slate-700 dark:bg-slate-900">
        <SlidersHorizontal className="h-8 w-8 text-slate-400" />
        <p className="mt-2 text-sm font-medium text-slate-700 dark:text-slate-300">
          Select or upload a dataset first
        </p>
        <p className="mt-1 text-xs text-slate-500">
          Go to Dataset Explorer to upload a CSV or load a synthetic demo dataset.
        </p>
      </div>
    );
  }

  const allColumns = [...activeDataset.numeric_columns, ...activeDataset.categorical_columns];

  const handleRun = async () => {
    setRunning(true);
    try {
      const res = await api.preprocessDataset(activeDataset.id, {
        missing_strategy: missingStrategy,
        remove_duplicates: removeDuplicates,
        scaling,
        encoding,
        target_column: targetColumn || null,
        test_size: testSize,
        random_state: randomState,
      });
      setResult(res);
      onDatasetCreated(res.new_dataset);
      onNotify(
        'success',
        'Preprocessing Complete',
        `Saved ${res.new_dataset.name} (${res.new_dataset.rows}×${res.new_dataset.columns})`
      );
    } catch (err) {
      onNotify('error', 'Preprocessing Failed', (err as Error).message);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Config Card */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4 dark:border-slate-800">
          <div>
            <h2 className="text-base font-semibold text-slate-900 dark:text-white">
              Configure Preprocessing Pipeline
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Creates a new cleaned dataset version while preserving your original CSV.
            </p>
          </div>
          <select
            value={activeDataset.id}
            onChange={(e) => {
              const found = datasets.find((d) => d.id === e.target.value);
              if (found) onSelectDataset(found);
            }}
            className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm font-medium text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-white"
          >
            {datasets.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name} ({d.rows}×{d.columns})
              </option>
            ))}
          </select>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          <div>
            <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
              Missing Value Handling
            </label>
            <select
              value={missingStrategy}
              onChange={(e) =>
                setMissingStrategy(e.target.value as PreprocessRequest['missing_strategy'])
              }
              className="mt-1.5 w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800 dark:text-white"
            >
              <option value="none">None (Keep as-is)</option>
              <option value="mean">Mean Imputation (Numeric)</option>
              <option value="median">Median Imputation (Numeric)</option>
              <option value="mode">Mode Imputation (All columns)</option>
              <option value="drop_rows">Drop Rows with Missing Values</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
              Feature Scaling
            </label>
            <select
              value={scaling}
              onChange={(e) => setScaling(e.target.value as PreprocessRequest['scaling'])}
              className="mt-1.5 w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800 dark:text-white"
            >
              <option value="none">None</option>
              <option value="standard">StandardScaler (Z-score)</option>
              <option value="minmax">MinMaxScaler (0 to 1)</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
              Categorical Encoding
            </label>
            <select
              value={encoding}
              onChange={(e) => setEncoding(e.target.value as PreprocessRequest['encoding'])}
              className="mt-1.5 w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800 dark:text-white"
            >
              <option value="none">None</option>
              <option value="onehot">One-Hot Encoding</option>
              <option value="label">Label Encoding</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
              Exclude Target Column (Optional)
            </label>
            <select
              value={targetColumn}
              onChange={(e) => setTargetColumn(e.target.value)}
              className="mt-1.5 w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800 dark:text-white"
            >
              <option value="">None (Transform all matching columns)</option>
              {allColumns.map((col) => (
                <option key={col} value={col}>
                  {col}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
              Train / Test Split Ratio ({Math.round((1 - testSize) * 100)}% /{' '}
              {Math.round(testSize * 100)}%)
            </label>
            <input
              type="range"
              min={0.1}
              max={0.4}
              step={0.05}
              value={testSize}
              onChange={(e) => setTestSize(Number(e.target.value))}
              className="mt-3 w-full accent-indigo-600"
            />
          </div>

          <div>
            <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
              Random State
            </label>
            <input
              type="number"
              value={randomState}
              onChange={(e) => setRandomState(Number(e.target.value))}
              className="mt-1.5 w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800 dark:text-white"
            />
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-4">
          <label className="inline-flex items-center gap-2 text-sm text-slate-700 dark:text-slate-300">
            <input
              type="checkbox"
              checked={removeDuplicates}
              onChange={(e) => setRemoveDuplicates(e.target.checked)}
              className="h-4 w-4 rounded accent-indigo-600"
            />
            Remove duplicate rows ({activeDataset.duplicate_rows} detected)
          </label>

          <button
            onClick={handleRun}
            disabled={running}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-xs hover:bg-indigo-500 disabled:opacity-50 transition-colors"
          >
            {running && <Loader2 className="h-4 w-4 animate-spin" />}
            Run Preprocessing Pipeline
          </button>
        </div>
      </div>

      {/* Before & After Comparison */}
      {result && (
        <div className="space-y-4">
          <div className="rounded-2xl border border-emerald-200 bg-emerald-50/70 p-4 dark:border-emerald-900/50 dark:bg-emerald-950/30">
            <div className="flex items-center gap-2 text-sm font-semibold text-emerald-800 dark:text-emerald-200">
              <CheckCircle2 className="h-4 w-4" />
              Applied Transformations
            </div>
            <ul className="mt-2 list-disc pl-5 text-xs text-emerald-800 dark:text-emerald-300 space-y-1">
              {result.applied_steps.map((step, i) => (
                <li key={i}>{step}</li>
              ))}
            </ul>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {[
              { title: 'Before Preprocessing', snap: result.before },
              { title: 'After Preprocessing', snap: result.after },
            ].map((panel) => (
              <div
                key={panel.title}
                className="rounded-2xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900"
              >
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                    {panel.title}
                  </h3>
                  {panel.title.startsWith('After') && (
                    <span className="inline-flex items-center gap-1 rounded-full bg-indigo-50 px-2.5 py-0.5 text-[11px] font-semibold text-indigo-700 dark:bg-indigo-500/15 dark:text-indigo-300">
                      <ArrowRight className="h-3 w-3" /> Active
                    </span>
                  )}
                </div>
                <div className="mt-3 grid grid-cols-2 gap-3 text-xs">
                  <div className="rounded-xl bg-slate-50 p-3 dark:bg-slate-800/60">
                    <span className="text-slate-500">Rows × Cols</span>
                    <p className="mt-0.5 text-base font-bold text-slate-900 dark:text-white">
                      {panel.snap.rows} × {panel.snap.columns}
                    </p>
                  </div>
                  <div className="rounded-xl bg-slate-50 p-3 dark:bg-slate-800/60">
                    <span className="text-slate-500">Missing / Duplicates</span>
                    <p className="mt-0.5 text-base font-bold text-slate-900 dark:text-white">
                      {panel.snap.missing_values} / {panel.snap.duplicate_rows}
                    </p>
                  </div>
                </div>
                <div className="mt-3 overflow-x-auto">
                  <table className="w-full text-left text-[11px]">
                    <thead>
                      <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
                        {Object.keys(panel.snap.sample_rows[0] ?? {}).map((col) => (
                          <th key={col} className="py-1.5 pr-3 font-semibold">
                            {col}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 dark:divide-slate-800/60">
                      {panel.snap.sample_rows.slice(0, 5).map((r, idx) => (
                        <tr key={idx}>
                          {Object.keys(panel.snap.sample_rows[0] ?? {}).map((col) => (
                            <td key={col} className="py-1.5 pr-3 whitespace-nowrap">
                              {r[col] !== null && r[col] !== undefined ? String(r[col]) : 'null'}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
