export type NavSection =
  | 'overview'
  | 'chat'
  | 'datasets'
  | 'preprocessing'
  | 'model-lab'
  | 'evaluation'
  | 'visualization'
  | 'history'
  | 'documentation'
  | 'settings';

export type ProblemType = 'classification' | 'regression' | 'clustering';

export type AlgorithmType =
  | 'linear_regression'
  | 'logistic_regression'
  | 'decision_tree'
  | 'random_forest'
  | 'knn'
  | 'svm'
  | 'kmeans';

export interface ColumnProfile {
  name: string;
  dtype: string;
  kind: 'numeric' | 'categorical';
  missing_count: number;
  unique_count: number;
}

export interface DatasetMetadata {
  id: string;
  name: string;
  original_filename: string;
  rows: number;
  columns: number;
  missing_values: number;
  duplicate_rows: number;
  numeric_columns: string[];
  categorical_columns: string[];
  is_preprocessed: boolean;
  parent_dataset_id?: string | null;
  preprocessing_summary?: {
    steps?: string[];
    split_info?: { total_rows: number; train_rows: number; test_rows: number };
  } | null;
  created_at: string;
}

export interface DatasetPreviewResponse {
  metadata: DatasetMetadata;
  column_profiles: ColumnProfile[];
  statistical_summary: Record<string, Record<string, number | string | null>>;
  preview_rows: Record<string, number | string | boolean | null>[];
  outliers?: Record<string, number>;
  correlation_matrix?: Record<string, Record<string, number | null>>;
}

export interface DatasetSnapshot {
  rows: number;
  columns: number;
  missing_values: number;
  duplicate_rows: number;
  numeric_columns: string[];
  categorical_columns: string[];
  sample_rows: Record<string, number | string | boolean | null>[];
}

export interface PreprocessRequest {
  missing_strategy: 'none' | 'drop_rows' | 'mean' | 'median' | 'mode';
  remove_duplicates: boolean;
  scaling: 'none' | 'standard' | 'minmax';
  encoding: 'none' | 'label' | 'onehot';
  target_column?: string | null;
  test_size: number;
  random_state: number;
  columns_to_scale?: string[] | null;
  columns_to_encode?: string[] | null;
}

export interface PreprocessResponse {
  new_dataset: DatasetMetadata;
  before: DatasetSnapshot;
  after: DatasetSnapshot;
  split_info: {
    total_rows: number;
    train_rows: number;
    test_rows: number;
  };
  applied_steps: string[];
}

export interface TrainModelRequest {
  dataset_id: string;
  problem_type: ProblemType;
  algorithm: AlgorithmType;
  target_column?: string | null;
  feature_columns: string[];
  test_size: number;
  random_state: number;
  hyperparameters: Record<string, unknown>;
  enable_cv?: boolean;
  enable_tuning?: boolean;
  feature_selection_k?: number | null;
}

export interface TrainModelResponse {
  experiment_id: string;
  dataset_id: string;
  dataset_name: string;
  problem_type: ProblemType;
  algorithm: AlgorithmType;
  target_column?: string | null;
  feature_columns: string[];
  metrics: Record<string, unknown>;
  primary_metric_name: string;
  primary_score: number | null;
  training_duration_ms: number;
  train_samples: number;
  test_samples: number;
}

export interface EvaluationResponse {
  experiment_id: string;
  dataset_name: string;
  problem_type: ProblemType;
  algorithm: AlgorithmType;
  target_column?: string | null;
  feature_columns: string[];
  metrics: Record<string, unknown>;
  primary_metric_name?: string | null;
  primary_score: number | null;
  training_duration_ms: number;
}

export interface ExperimentSummary {
  id: string;
  dataset_id: string;
  dataset_name: string;
  problem_type: ProblemType;
  algorithm: AlgorithmType;
  target_column?: string | null;
  primary_metric_name?: string | null;
  primary_score: number | null;
  training_duration_ms: number;
  created_at: string;
}

export interface ExperimentDetail extends ExperimentSummary {
  feature_columns: string[];
  test_size: number;
  random_state: number;
  hyperparameters: Record<string, unknown>;
  metrics: Record<string, unknown>;
}

export interface OverviewStatsResponse {
  total_datasets: number;
  total_experiments: number;
  best_model_accuracy: number | null;
  best_model_name: string | null;
  avg_training_duration_ms: number | null;
  recent_experiments: ExperimentSummary[];
  dataset_activity: Array<{ date: string; datasets: number; experiments: number }>;
  model_comparison: Array<{ model: string; avg_score: number; runs: number }>;
}

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
}

export interface ChatResponse {
  configured: boolean;
  reply: string;
  model?: string | null;
  error?: string | null;
}

export interface HealthResponse {
  status: string;
  app: string;
  environment: string;
  groq_configured: boolean;
}

export interface RAGRetrievedChunk {
  rank: number;
  score: number;
  row_id: string;
  category: string;
  programme_applicability: string;
  verification_status: string;
  question: string;
  answer: string;
  source_name: string;
  source_url: string;
  notes: string;
  chunk_text: string;
}

export interface RAGQueryRequest {
  dataset_id: string;
  question: string;
  top_k?: number;
  similarity_threshold?: number;
  category_filter?: string | null;
  programme_filter?: string | null;
  model?: string | null;
}

export interface RAGQueryResponse {
  dataset_id: string;
  dataset_name: string;
  configured: boolean;
  answer: string;
  abstained: boolean;
  abstention_reason?: string | null;
  top_score: number;
  model_used?: string | null;
  retrieved: RAGRetrievedChunk[];
  error?: string | null;
}

export interface RAGIndexResponse {
  dataset_id: string;
  dataset_name: string;
  indexed_rows: number;
  categories: string[];
  programmes: string[];
}
