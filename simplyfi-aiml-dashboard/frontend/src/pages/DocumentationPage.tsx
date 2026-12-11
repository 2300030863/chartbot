import { useState } from 'react';
import { CodeBlock } from '../components/CodeBlock';

interface AlgoDoc {
  id: string;
  name: string;
  task: string;
  whenToUse: string;
  pros: string[];
  cons: string[];
  parameters: string[];
  metrics: string;
  code: string;
}

const ALGO_DOCS: AlgoDoc[] = [
  {
    id: 'linear_regression',
    name: 'Linear Regression',
    task: 'Regression',
    whenToUse: 'Predicting continuous numeric targets when relationships are approximately linear.',
    pros: ['Fast and highly interpretable coefficients', 'No hyperparameter tuning required', 'Low variance'],
    cons: ['Sensitive to outliers', 'Assumes linearity and feature independence'],
    parameters: ['fit_intercept (bool)'],
    metrics: 'MAE, MSE, RMSE, R² Score',
    code: `from sklearn.linear_model import LinearRegression\nfrom sklearn.metrics import r2_score, mean_squared_error\n\nmodel = LinearRegression()\nmodel.fit(X_train, y_train)\npreds = model.predict(X_test)\nprint("R2:", r2_score(y_test, preds))`,
  },
  {
    id: 'logistic_regression',
    name: 'Logistic Regression',
    task: 'Classification',
    whenToUse: 'Binary or multiclass classification when calibrated probabilities and linear boundaries work well.',
    pros: ['Outputs well-calibrated probabilities', 'Fast training and inference', 'Regularization via C'],
    cons: ['Struggles with complex non-linear boundaries without feature engineering'],
    parameters: ['C (inverse regularization strength)', 'max_iter'],
    metrics: 'Accuracy, Precision, Recall, F1-score, Confusion Matrix',
    code: `from sklearn.linear_model import LogisticRegression\nfrom sklearn.metrics import accuracy_score\n\nclf = LogisticRegression(C=1.0, max_iter=1000)\nclf.fit(X_train, y_train)\nprint("Accuracy:", accuracy_score(y_test, clf.predict(X_test)))`,
  },
  {
    id: 'decision_tree',
    name: 'Decision Tree',
    task: 'Classification & Regression',
    whenToUse: 'Tabular data with non-linear interactions where human-readable rules are valuable.',
    pros: ['Handles non-linear features', 'No feature scaling required', 'Easy to visualize'],
    cons: ['Prone to overfitting if max_depth is unconstrained'],
    parameters: ['max_depth', 'min_samples_split', 'criterion'],
    metrics: 'Accuracy / F1 (Classification) or RMSE / R² (Regression)',
    code: `from sklearn.tree import DecisionTreeClassifier\n\nclf = DecisionTreeClassifier(max_depth=5, random_state=42)\nclf.fit(X_train, y_train)`,
  },
  {
    id: 'random_forest',
    name: 'Random Forest',
    task: 'Classification & Regression',
    whenToUse: 'Strong general-purpose baseline for tabular datasets needing high accuracy and robustness.',
    pros: ['Reduces overfitting via bagging', 'Provides feature importances', 'Handles mixed features'],
    cons: ['Larger memory footprint and slower than single trees'],
    parameters: ['n_estimators', 'max_depth', 'random_state'],
    metrics: 'Accuracy / F1 (Classification) or RMSE / R² (Regression)',
    code: `from sklearn.ensemble import RandomForestClassifier\n\nrf = RandomForestClassifier(n_estimators=100, random_state=42)\nrf.fit(X_train, y_train)`,
  },
  {
    id: 'knn',
    name: 'K-Nearest Neighbors (KNN)',
    task: 'Classification & Regression',
    whenToUse: 'Small-to-medium datasets where local similarity in scaled feature space is meaningful.',
    pros: ['Simple non-parametric intuition', 'Zero training phase'],
    cons: ['Requires feature scaling', 'Slow prediction on large datasets'],
    parameters: ['n_neighbors (K)', 'weights', 'metric'],
    metrics: 'Accuracy / F1 or MAE / R²',
    code: `from sklearn.neighbors import KNeighborsClassifier\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.pipeline import make_pipeline\n\npipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))\npipe.fit(X_train, y_train)`,
  },
  {
    id: 'svm',
    name: 'Support Vector Machine (SVM)',
    task: 'Classification & Regression',
    whenToUse: 'High-dimensional or medium-sized datasets with clear margins or kernelized boundaries.',
    pros: ['Effective in high-dimensional spaces', 'Flexible via RBF/linear/poly kernels'],
    cons: ['Sensitive to scaling and C/gamma tuning', 'Slower on very large datasets'],
    parameters: ['C', 'kernel (rbf, linear, poly)', 'gamma'],
    metrics: 'Accuracy / F1 or RMSE / R²',
    code: `from sklearn.svm import SVC\n\nsvm = SVC(C=1.0, kernel="rbf", probability=True)\nsvm.fit(X_train, y_train)`,
  },
  {
    id: 'kmeans',
    name: 'K-Means Clustering',
    task: 'Unsupervised Clustering',
    whenToUse: 'Discovering K spherical groups/segments in unlabelled numeric data.',
    pros: ['Scales efficiently', 'Easy to interpret centroids'],
    cons: ['Must specify K upfront', 'Sensitive to feature scaling and outliers'],
    parameters: ['n_clusters (K)', 'n_init', 'random_state'],
    metrics: 'Silhouette Score (-1 to 1), Inertia (WCSS)',
    code: `from sklearn.cluster import KMeans\nfrom sklearn.metrics import silhouette_score\n\nkm = KMeans(n_clusters=3, random_state=42, n_init="auto")\nlabels = km.fit_predict(X_scaled)\nprint("Silhouette:", silhouette_score(X_scaled, labels))`,
  },
];

export function DocumentationPage() {
  const [selectedId, setSelectedId] = useState(ALGO_DOCS[0].id);
  const doc = ALGO_DOCS.find((d) => d.id === selectedId) ?? ALGO_DOCS[0];

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-4">
      <div className="space-y-1.5 rounded-2xl border border-slate-200 bg-white p-3 h-fit dark:border-slate-800 dark:bg-slate-900">
        <p className="px-2.5 py-1 text-xs font-semibold uppercase tracking-wider text-slate-400">
          Algorithms
        </p>
        {ALGO_DOCS.map((item) => (
          <button
            key={item.id}
            onClick={() => setSelectedId(item.id)}
            className={`w-full rounded-xl px-3 py-2 text-left text-sm font-medium transition-colors ${
              item.id === selectedId
                ? 'bg-indigo-50 text-indigo-700 dark:bg-indigo-500/15 dark:text-indigo-300'
                : 'text-slate-600 hover:bg-slate-50 dark:text-slate-400 dark:hover:bg-slate-800'
            }`}
          >
            {item.name}
          </button>
        ))}
      </div>

      <div className="lg:col-span-3 space-y-5 rounded-2xl border border-slate-200 bg-white p-6 dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-4 dark:border-slate-800">
          <h2 className="text-xl font-bold text-slate-900 dark:text-white">{doc.name}</h2>
          <span className="rounded-full bg-indigo-50 px-3 py-1 text-xs font-semibold text-indigo-700 dark:bg-indigo-500/15 dark:text-indigo-300">
            {doc.task}
          </span>
        </div>

        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            When to Use
          </h3>
          <p className="mt-1 text-sm text-slate-700 dark:text-slate-300">{doc.whenToUse}</p>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div className="rounded-xl bg-emerald-50/70 p-4 dark:bg-emerald-950/30">
            <h4 className="text-xs font-semibold uppercase text-emerald-800 dark:text-emerald-300">
              Advantages
            </h4>
            <ul className="mt-2 list-disc pl-4 text-xs text-emerald-900 dark:text-emerald-200 space-y-1">
              {doc.pros.map((p) => (
                <li key={p}>{p}</li>
              ))}
            </ul>
          </div>
          <div className="rounded-xl bg-rose-50/70 p-4 dark:bg-rose-950/30">
            <h4 className="text-xs font-semibold uppercase text-rose-800 dark:text-rose-300">
              Limitations
            </h4>
            <ul className="mt-2 list-disc pl-4 text-xs text-rose-900 dark:text-rose-200 space-y-1">
              {doc.cons.map((c) => (
                <li key={c}>{c}</li>
              ))}
            </ul>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 text-sm">
          <div>
            <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Key Parameters
            </h4>
            <p className="mt-1 text-xs text-slate-700 dark:text-slate-300">
              {doc.parameters.join(', ')}
            </p>
          </div>
          <div>
            <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Evaluation Metrics
            </h4>
            <p className="mt-1 text-xs text-slate-700 dark:text-slate-300">{doc.metrics}</p>
          </div>
        </div>

        <div>
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Example Python Code
          </h4>
          <CodeBlock code={doc.code} language="python" />
        </div>
      </div>
    </div>
  );
}
