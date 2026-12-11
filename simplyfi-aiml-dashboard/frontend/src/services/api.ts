import type {
  ChatMessage,
  ChatResponse,
  DatasetMetadata,
  DatasetPreviewResponse,
  EvaluationResponse,
  ExperimentDetail,
  ExperimentSummary,
  HealthResponse,
  OverviewStatsResponse,
  PreprocessRequest,
  PreprocessResponse,
  RAGIndexResponse,
  RAGQueryRequest,
  RAGQueryResponse,
  TrainModelRequest,
  TrainModelResponse,
} from '../types/api';

const API_BASE =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') ||
  'http://localhost:8000/api';

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) {
    let message = `Request failed with status ${response.status}`;
    try {
      const payload = await response.json();
      if (payload?.detail) {
        message =
          typeof payload.detail === 'string'
            ? payload.detail
            : JSON.stringify(payload.detail);
      }
    } catch {
      // keep fallback message
    }
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}

export const api = {
  getHealth: () => request<HealthResponse>('/health'),

  getOverview: () => request<OverviewStatsResponse>('/overview'),

  listDatasets: () => request<DatasetMetadata[]>('/datasets'),

  uploadDataset: (file: File) => {
    const formData = new FormData();
    formData.append('file', file);
    return request<DatasetMetadata>('/datasets/upload', {
      method: 'POST',
      body: formData,
    });
  },

  loadSampleDataset: (filename: string) =>
    request<DatasetMetadata>(`/datasets/sample/${encodeURIComponent(filename)}`, {
      method: 'POST',
    }),

  previewDataset: (datasetId: string) =>
    request<DatasetPreviewResponse>(`/datasets/${datasetId}/preview`),

  getDatasetDownloadUrl: (datasetId: string) => `${API_BASE}/datasets/${datasetId}/download`,

  preprocessDataset: (datasetId: string, body: PreprocessRequest) =>
    request<PreprocessResponse>(`/datasets/${datasetId}/preprocess`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  trainModel: (body: TrainModelRequest) =>
    request<TrainModelResponse>('/models/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  evaluateModel: (experimentId: string) =>
    request<EvaluationResponse>(`/models/${experimentId}/evaluate`),

  listExperiments: () => request<ExperimentSummary[]>('/experiments'),

  getExperiment: (experimentId: string) =>
    request<ExperimentDetail>(`/experiments/${experimentId}`),

  getChatStatus: () =>
    request<{ configured: boolean; model: string | null }>('/chat/status'),

  sendChat: (message: string, history: ChatMessage[], experimentId?: string | null) =>
    request<ChatResponse>('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message,
        history,
        experiment_id: experimentId || null,
      }),
    }),

  uploadRagDataset: (file: File) => {
    const formData = new FormData();
    formData.append('file', file);
    return request<DatasetMetadata>('/rag/upload', {
      method: 'POST',
      body: formData,
    });
  },

  buildRagIndex: (datasetId: string) =>
    request<RAGIndexResponse>(`/rag/index/${datasetId}`, {
      method: 'POST',
    }),

  queryRag: (body: RAGQueryRequest) =>
    request<RAGQueryResponse>('/rag/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
};
