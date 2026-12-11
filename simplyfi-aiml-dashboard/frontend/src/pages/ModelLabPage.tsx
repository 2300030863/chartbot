import { Cpu, Loader2, Play, Sparkles } from 'lucide-react';
import { useEffect, useState } from 'react';
import { api } from '../services/api';
import type {
  AlgorithmType,
  DatasetMetadata,
  ProblemType,
  TrainModelResponse,
} from '../types/api';

interface ModelLabPageProps {
  datasets: DatasetMetadata[];
  activeDataset: DatasetMetadata | null;
  onSelectDataset: (dataset: DatasetMetadata) => void;
  onTrained: (res: TrainModelResponse) => void;
  onViewEvaluation: (experimentId: string) => void;
  onNotify: (type: 'success' | 'error' | 'info', title: string, message?: string) => void;
}

const ALGORITHMS_BY_PROBLEM: Record<
  ProblemType,
  Array<{ id: AlgorithmType; label: string; desc: string }>
> = {
  classification: [
    { id: 'logistic_regression', label: 'Logistic Regression', desc: 'Linear binary/multiclass classifier' },
    { id: 'decision_tree', label: 'Decision Tree', desc: 'Interpretable rule-based splits' },
    { id: 'random_forest', label: 'Random Forest', desc: 'Ensemble of decision trees' },
    { id: 'knn', label: 'K-Nearest Neighbors (KNN)', desc: 'Distance-based non-parametric classifier' },
    { id: 'svm', label: 'Support Vector Machine (SVM)', desc: 'Margin-maximizing hyperplane classifier' },
  ],
  regression: [
    { id: 'linear_regression', label: 'Linear Regression', desc: 'Ordinary least squares linear fit' },
    { id: 'decision_tree', label: 'Decision Tree Regressor', desc: 'Non-linear tree-based regression' },
    { id: 'random_forest', label: 'Random Forest Regressor', desc: 'Ensemble regression trees' },
    { id: 'knn', label: 'KNN Regressor', desc: 'Local neighbor average prediction' },
    { id: 'svm', label: 'Support Vector Regressor (SVR)', desc: 'Kernel-based continuous regression' },
  ],
  clustering: [
    { id: 'kmeans', label: 'K-Means Clustering', desc: 'Centroid-based unsupervised clustering' },
  ],
};

export function ModelLabPage({
  datasets,
  activeDataset,
  onSelectDataset,
  onTrained,
  onViewEvaluation,
  onNotify,
}: ModelLabPageProps) {
  const [problemType, setProblemType] = useState<ProblemType>('classification');
  const [targetColumn, setTargetColumn] = useState<string>('');
  const [featureColumns, setFeatureColumns] = useState<string[]>([]);
  const [algorithm, setAlgorithm] = useState<AlgorithmType>('random_forest');
  const [testSize, setTestSize] = useState<number>(0.2);
  const [randomState, setRandomState] = useState<number>(42);

  // Hyperparameters
  const [nEstimators, setNEstimators] = useState<number>(100);
  const [maxDepth, setMaxDepth] = useState<string>('');
  const [nNeighbors, setNNeighbors] = useState<number>(5);
  const [cParam, setCParam] = useState<number>(1.0);
  const [kernel, setKernel] = useState<string>('rbf');
  const [nClusters, setNClusters] = useState<number>(3);
  const [enableCv, setEnableCv] = useState<boolean>(true);
  const [enableTuning, setEnableTuning] = useState<boolean>(false);
  const [featureSelectionK, setFeatureSelectionK] = useState<string>('');

  const [training, setTraining] = useState(false);
  const [lastResult, setLastResult] = useState<TrainModelResponse | null>(null);

  // Initialize target & features when dataset changes
  useEffect(() => {
    if (!activeDataset) return;
    const allCols = [...activeDataset.numeric_columns, ...activeDataset.categorical_columns];
    const defaultTarget = allCols[allCols.length - 1] || '';
    setTargetColumn(defaultTarget);
    setFeatureColumns(allCols.filter((c) => c !== defaultTarget));

    if (activeDataset.categorical_columns.includes(defaultTarget)) {
      setProblemType('classification');
      setAlgorithm('random_forest');
    } else {
      setProblemType('regression');
      setAlgorithm('linear_regression');
    }
  }, [activeDataset]);

  // Keep algorithm valid when problemType changes
  useEffect(() => {
    const allowed = ALGORITHMS_BY_PROBLEM[problemType].map((a) => a.id);
    if (!allowed.includes(algorithm)) {
      setAlgorithm(allowed[0]);
    }
  }, [problemType, algorithm]);

  if (!activeDataset) {
    return (
      <div className="flex h-64 flex-col items-center justify-center rounded-2xl border border-dashed border-slate-300 bg-white p-6 text-center dark:border-slate-700 dark:bg-slate-900">
        <Cpu className="h-8 w-8 text-slate-400" />
        <p className="mt-2 text-sm font-medium text-slate-700 dark:text-slate-300">
          No dataset selected
        </p>
        <p className="mt-1 text-xs text-slate-500">
          Upload a dataset or load a demo dataset in Dataset Explorer first.
        </p>
      </div>
    );
  }

  const allColumns = [...activeDataset.numeric_columns, ...activeDataset.categorical_columns];

  const handleTargetChange = (col: string) => {
    setTargetColumn(col);
    setFeatureColumns((prev) => prev.filter((c) => c !== col));
    if (activeDataset.categorical_columns.includes(col)) {
      setProblemType('classification');
    } else if (activeDataset.numeric_columns.includes(col)) {
      setProblemType('regression');
    }
  };

  const toggleFeature = (col: string) => {
    setFeatureColumns((prev) =>
      prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col]
    );
  };

  const handleTrain = async () => {
    if (featureColumns.length === 0) {
      onNotify('error', 'Validation Error', 'Select at least one feature column.');
      return;
    }
    if (problemType !== 'clustering' && !targetColumn) {
      onNotify('error', 'Validation Error', 'Select a target column.');
      return;
    }

    const hyperparameters: Record<string, unknown> = {};
    if (algorithm === 'random_forest') {
      hyperparameters.n_estimators = nEstimators;
      if (maxDepth) hyperparameters.max_depth = Number(maxDepth);
    } else if (algorithm === 'decision_tree' && maxDepth) {
      hyperparameters.max_depth = Number(maxDepth);
    } else if (algorithm === 'knn') {
      hyperparameters.n_neighbors = nNeighbors;
    } else if (algorithm === 'svm') {
      hyperparameters.C = cParam;
      hyperparameters.kernel = kernel;
    } else if (algorithm === 'logistic_regression') {
      hyperparameters.C = cParam;
    } else if (algorithm === 'kmeans') {
      hyperparameters.n_clusters = nClusters;
    }

    setTraining(true);
    try {
      const res = await api.trainModel({
        dataset_id: activeDataset.id,
        problem_type: problemType,
        algorithm,
        target_column: problemType === 'clustering' ? null : targetColumn,
        feature_columns: featureColumns,
        test_size: testSize,
        random_state: randomState,
        hyperparameters,
        enable_cv: enableCv,
        enable_tuning: enableTuning,
        feature_selection_k: featureSelectionK ? Number(featureSelectionK) : null,
      });
      setLastResult(res);
      onTrained(res);
      onNotify(
        'success',
        'Model Trained Successfully',
        `${res.algorithm.replace(/_/g, ' ')} • ${res.primary_metric_name}: ${res.primary_score ?? 'N/A'}`
      );
    } catch (err) {
      onNotify('error', 'Training Failed', (err as Error).message);
    } finally {
      setTraining(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4 dark:border-slate-800">
          <div>
            <h2 className="text-base font-semibold text-slate-900 dark:text-white">
              Scikit-learn Training Studio
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Automatic ColumnTransformer pipeline handles numeric scaling and categorical encoding.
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

        <div className="mt-5 grid grid-cols-1 gap-6 lg:grid-cols-3">
          {/* Problem & Target */}
          <div className="space-y-4">
            <div>
              <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
                Problem Type
              </label>
              <div className="mt-1.5 grid grid-cols-3 gap-1.5 rounded-xl bg-slate-100 p-1 dark:bg-slate-800">
                {(['classification', 'regression', 'clustering'] as ProblemType[]).map((pt) => (
                  <button
                    key={pt}
                    type="button"
                    onClick={() => setProblemType(pt)}
                    className={`rounded-lg py-1.5 text-xs font-semibold capitalize transition-all ${
                      problemType === pt
                        ? 'bg-white text-indigo-600 shadow-xs dark:bg-slate-700 dark:text-white'
                        : 'text-slate-600 dark:text-slate-400'
                    }`}
                  >
                    {pt}
                  </button>
                ))}
              </div>
            </div>

            {problemType !== 'clustering' && (
              <div>
                <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
                  Target Column (y)
                </label>
                <select
                  value={targetColumn}
                  onChange={(e) => handleTargetChange(e.target.value)}
                  className="mt-1.5 w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800 dark:text-white"
                >
                  {allColumns.map((col) => (
                    <option key={col} value={col}>
                      {col}{' '}
                      {activeDataset.numeric_columns.includes(col) ? '(numeric)' : '(categorical)'}
                    </option>
                  ))}
                </select>
              </div>
            )}

            <div>
              <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
                Algorithm
              </label>
              <select
                value={algorithm}
                onChange={(e) => setAlgorithm(e.target.value as AlgorithmType)}
                className="mt-1.5 w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800 dark:text-white"
              >
                {ALGORITHMS_BY_PROBLEM[problemType].map((alg) => (
                  <option key={alg.id} value={alg.id}>
                    {alg.label}
                  </option>
                ))}
              </select>
              <p className="mt-1 text-[11px] text-slate-500">
                {ALGORITHMS_BY_PROBLEM[problemType].find((a) => a.id === algorithm)?.desc}
              </p>
            </div>
          </div>

          {/* Feature Selection */}
          <div>
            <div className="flex items-center justify-between">
              <label className="text-xs font-semibold text-slate-700 dark:text-slate-300">
                Feature Columns (X) — {featureColumns.length} selected
              </label>
              <button
                type="button"
                onClick={() =>
                  setFeatureColumns(
                    allColumns.filter((c) => problemType === 'clustering' || c !== targetColumn)
                  )
                }
                className="text-xs font-medium text-indigo-600 hover:underline dark:text-indigo-400"
              >
                Select all
              </button>
            </div>
            <div className="mt-2 max-h-56 overflow-y-auto rounded-xl border border-slate-200 p-2.5 space-y-1.5 dark:border-slate-800">
              {allColumns
                .filter((c) => problemType === 'clustering' || c !== targetColumn)
                .map((col) => (
                  <label
                    key={col}
                    className="flex cursor-pointer items-center justify-between rounded-lg px-2.5 py-1.5 text-xs hover:bg-slate-50 dark:hover:bg-slate-800/60"
                  >
                    <span className="flex items-center gap-2 font-medium text-slate-700 dark:text-slate-200">
                      <input
                        type="checkbox"
                        checked={featureColumns.includes(col)}
                        onChange={() => toggleFeature(col)}
                        className="h-3.5 w-3.5 rounded accent-indigo-600"
                      />
                      {col}
                    </span>
                    <span className="text-[10px] text-slate-400">
                      {activeDataset.numeric_columns.includes(col) ? 'num' : 'cat'}
                    </span>
                  </label>
                ))}
            </div>
          </div>

          {/* Hyperparameters & Split */}
          <div className="space-y-4">
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
                  Test Size
                </label>
                <input
                  type="number"
                  min={0.1}
                  max={0.5}
                  step={0.05}
                  value={testSize}
                  onChange={(e) => setTestSize(Number(e.target.value))}
                  disabled={problemType === 'clustering'}
                  className="mt-1.5 w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm disabled:opacity-50 dark:border-slate-700 dark:bg-slate-800 dark:text-white"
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

            {algorithm === 'random_forest' && (
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
                    n_estimators
                  </label>
                  <input
                    type="number"
                    min={10}
                    max={500}
                    value={nEstimators}
                    onChange={(e) => setNEstimators(Number(e.target.value))}
                    className="mt-1.5 w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800 dark:text-white"
                  />
                </div>
                <div>
                  <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
                    max_depth (opt)
                  </label>
                  <input
                    type="number"
                    min={1}
                    placeholder="None"
                    value={maxDepth}
                    onChange={(e) => setMaxDepth(e.target.value)}
                    className="mt-1.5 w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800 dark:text-white"
                  />
                </div>
              </div>
            )}

            {algorithm === 'decision_tree' && (
              <div>
                <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
                  max_depth (optional)
                </label>
                <input
                  type="number"
                  min={1}
                  placeholder="None (unlimited)"
                  value={maxDepth}
                  onChange={(e) => setMaxDepth(e.target.value)}
                  className="mt-1.5 w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800 dark:text-white"
                />
              </div>
            )}

            {algorithm === 'knn' && (
              <div>
                <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
                  n_neighbors (K)
                </label>
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={nNeighbors}
                  onChange={(e) => setNNeighbors(Number(e.target.value))}
                  className="mt-1.5 w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800 dark:text-white"
                />
              </div>
            )}

            {(algorithm === 'svm' || algorithm === 'logistic_regression') && (
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
                    Regularization (C)
                  </label>
                  <input
                    type="number"
                    step={0.1}
                    min={0.01}
                    value={cParam}
                    onChange={(e) => setCParam(Number(e.target.value))}
                    className="mt-1.5 w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800 dark:text-white"
                  />
                </div>
                {algorithm === 'svm' && (
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
                      Kernel
                    </label>
                    <select
                      value={kernel}
                      onChange={(e) => setKernel(e.target.value)}
                      className="mt-1.5 w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800 dark:text-white"
                    >
                      <option value="rbf">rbf</option>
                      <option value="linear">linear</option>
                      <option value="poly">poly</option>
                    </select>
                  </div>
                )}
              </div>
            )}

            {algorithm === 'kmeans' && (
              <div>
                <label className="block text-xs font-semibold text-slate-700 dark:text-slate-300">
                  Number of Clusters (K)
                </label>
                <input
                  type="number"
                  min={2}
                  max={15}
                  value={nClusters}
                  onChange={(e) => setNClusters(Number(e.target.value))}
                  className="mt-1.5 w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-800 dark:text-white"
                />
              </div>
            )}

            {problemType !== 'clustering' && (
              <div className="space-y-2 rounded-xl border border-slate-200 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-800/40">
                <label className="flex items-center gap-2 text-xs font-medium text-slate-700 dark:text-slate-300">
                  <input
                    type="checkbox"
                    checked={enableCv}
                    onChange={(e) => setEnableCv(e.target.checked)}
                    className="h-3.5 w-3.5 rounded accent-indigo-600"
                  />
                  Enable K-Fold Cross-Validation (Train Split Only)
                </label>
                <label className="flex items-center gap-2 text-xs font-medium text-slate-700 dark:text-slate-300">
                  <input
                    type="checkbox"
                    checked={enableTuning}
                    onChange={(e) => setEnableTuning(e.target.checked)}
                    className="h-3.5 w-3.5 rounded accent-indigo-600"
                  />
                  Hyperparameter Tuning (GridSearchCV)
                </label>
                <div>
                  <label className="block text-[11px] font-medium text-slate-500">
                    SelectKBest Feature Selection (optional top-K)
                  </label>
                  <input
                    type="number"
                    min={1}
                    placeholder="All features"
                    value={featureSelectionK}
                    onChange={(e) => setFeatureSelectionK(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs dark:border-slate-700 dark:bg-slate-800 dark:text-white"
                  />
                </div>
              </div>
            )}

            <button
              onClick={handleTrain}
              disabled={training}
              className="mt-2 flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-3 text-sm font-semibold text-white shadow-sm hover:bg-indigo-500 disabled:opacity-50 transition-colors"
            >
              {training ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
              {training ? 'Training Scikit-learn Model...' : 'Train & Save Model'}
            </button>
          </div>
        </div>
      </div>

      {/* Immediate Result Banner */}
      {lastResult && (
        <div className="flex flex-col gap-4 rounded-2xl border border-emerald-200 bg-emerald-50/70 p-5 sm:flex-row sm:items-center sm:justify-between dark:border-emerald-900/50 dark:bg-emerald-950/30">
          <div>
            <div className="flex items-center gap-2 text-sm font-semibold text-emerald-800 dark:text-emerald-200">
              <Sparkles className="h-4 w-4" />
              Training Completed in {lastResult.training_duration_ms.toFixed(2)} ms
            </div>
            <p className="mt-1 text-xs text-emerald-700 dark:text-emerald-300">
              {lastResult.algorithm.replace(/_/g, ' ')} on <strong>{lastResult.dataset_name}</strong>{' '}
              • {lastResult.primary_metric_name}:{' '}
              <strong>
                {lastResult.primary_score !== null ? lastResult.primary_score.toFixed(4) : 'N/A'}
              </strong>{' '}
              ({lastResult.train_samples} train / {lastResult.test_samples} test samples)
            </p>
          </div>
          <button
            onClick={() => onViewEvaluation(lastResult.experiment_id)}
            className="rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500 transition-colors"
          >
            Open Detailed Evaluation
          </button>
        </div>
      )}
    </div>
  );
}
