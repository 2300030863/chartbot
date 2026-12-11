import { useCallback, useEffect, useState } from 'react';
import { Sidebar } from './components/Sidebar';
import { ToastContainer, type ToastItem } from './components/Toast';
import { TopNav } from './components/TopNav';
import { ChatAssistantPage } from './pages/ChatAssistantPage';
import { DatasetExplorerPage } from './pages/DatasetExplorerPage';
import { DocumentationPage } from './pages/DocumentationPage';
import { EvaluationPage } from './pages/EvaluationPage';
import { ExperimentHistoryPage } from './pages/ExperimentHistoryPage';
import { ModelLabPage } from './pages/ModelLabPage';
import { OverviewPage } from './pages/OverviewPage';
import { PreprocessingPage } from './pages/PreprocessingPage';
import { SettingsPage } from './pages/SettingsPage';
import { VisualizationPage } from './pages/VisualizationPage';
import { api } from './services/api';
import type {
  DatasetMetadata,
  ExperimentSummary,
  HealthResponse,
  NavSection,
  OverviewStatsResponse,
  TrainModelResponse,
} from './types/api';

export function App() {
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    const saved = localStorage.getItem('simplyfi_theme');
    return saved ? saved === 'dark' : true;
  });
  const [activeSection, setActiveSection] = useState<NavSection>('overview');
  const [mobileOpen, setMobileOpen] = useState(false);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [overview, setOverview] = useState<OverviewStatsResponse | null>(null);
  const [loadingOverview, setLoadingOverview] = useState(false);
  const [datasets, setDatasets] = useState<DatasetMetadata[]>([]);
  const [activeDataset, setActiveDataset] = useState<DatasetMetadata | null>(null);
  const [experiments, setExperiments] = useState<ExperimentSummary[]>([]);
  const [selectedExperimentId, setSelectedExperimentId] = useState<string | null>(null);
  const [chatExperimentId, setChatExperimentId] = useState<string | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) root.classList.add('dark');
    else root.classList.remove('dark');
    localStorage.setItem('simplyfi_theme', darkMode ? 'dark' : 'light');
  }, [darkMode]);

  const notify = useCallback(
    (type: ToastItem['type'], title: string, message?: string) => {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      setToasts((prev) => [...prev, { id, type, title, message }]);
      setTimeout(() => {
        setToasts((prev) => prev.filter((t) => t.id !== id));
      }, 4500);
    },
    []
  );

  const refreshAll = useCallback(async () => {
    setLoadingOverview(true);
    try {
      const [h, ov, ds, exps] = await Promise.all([
        api.getHealth(),
        api.getOverview(),
        api.listDatasets(),
        api.listExperiments(),
      ]);
      setHealth(h);
      setOverview(ov);
      setDatasets(ds);
      setExperiments(exps);
      setActiveDataset((prev) => prev ?? ds[0] ?? null);
      setSelectedExperimentId((prev) => prev ?? exps[0]?.id ?? null);
    } catch {
      setHealth(null);
    } finally {
      setLoadingOverview(false);
    }
  }, []);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  const handleDatasetCreated = (dataset: DatasetMetadata) => {
    setDatasets((prev) => [dataset, ...prev]);
    setActiveDataset(dataset);
    refreshAll();
  };

  const handleModelTrained = (res: TrainModelResponse) => {
    setSelectedExperimentId(res.experiment_id);
    refreshAll();
  };

  const handleOpenEvaluation = (experimentId: string) => {
    setSelectedExperimentId(experimentId);
    setActiveSection('evaluation');
  };

  const handleAskAI = (experimentId: string) => {
    setChatExperimentId(experimentId);
    setActiveSection('chat');
  };

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      <Sidebar
        activeSection={activeSection}
        onSelect={setActiveSection}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
      />

      <div className="flex flex-1 flex-col min-w-0">
        <TopNav
          activeSection={activeSection}
          darkMode={darkMode}
          onToggleTheme={() => setDarkMode((d) => !d)}
          onOpenMobile={() => setMobileOpen(true)}
          activeDataset={activeDataset}
          backendOnline={Boolean(health)}
        />

        <main className="flex-1 p-4 sm:p-6 max-w-7xl w-full mx-auto">
          {activeSection === 'overview' && (
            <OverviewPage
              overview={overview}
              loading={loadingOverview}
              onRefresh={refreshAll}
              onNavigate={setActiveSection}
              onSelectExperiment={handleOpenEvaluation}
            />
          )}

          {activeSection === 'chat' && (
            <ChatAssistantPage
              datasets={datasets}
              activeDataset={activeDataset}
              onSelectDataset={setActiveDataset}
              onDatasetCreated={handleDatasetCreated}
              experiments={experiments}
              initialExperimentId={chatExperimentId}
              onNotify={notify}
            />
          )}

          {activeSection === 'datasets' && (
            <DatasetExplorerPage
              datasets={datasets}
              activeDataset={activeDataset}
              onSelectDataset={setActiveDataset}
              onDatasetCreated={handleDatasetCreated}
              onNotify={notify}
            />
          )}

          {activeSection === 'preprocessing' && (
            <PreprocessingPage
              datasets={datasets}
              activeDataset={activeDataset}
              onSelectDataset={setActiveDataset}
              onDatasetCreated={handleDatasetCreated}
              onNotify={notify}
            />
          )}

          {activeSection === 'model-lab' && (
            <ModelLabPage
              datasets={datasets}
              activeDataset={activeDataset}
              onSelectDataset={setActiveDataset}
              onTrained={handleModelTrained}
              onViewEvaluation={handleOpenEvaluation}
              onNotify={notify}
            />
          )}

          {activeSection === 'evaluation' && (
            <EvaluationPage
              experiments={experiments}
              selectedExperimentId={selectedExperimentId}
              onSelectExperiment={setSelectedExperimentId}
              onAskAI={handleAskAI}
            />
          )}

          {activeSection === 'visualization' && (
            <VisualizationPage
              datasets={datasets}
              activeDataset={activeDataset}
              onSelectDataset={setActiveDataset}
            />
          )}

          {activeSection === 'history' && (
            <ExperimentHistoryPage
              experiments={experiments}
              onSelectExperiment={handleOpenEvaluation}
            />
          )}

          {activeSection === 'documentation' && <DocumentationPage />}

          {activeSection === 'settings' && (
            <SettingsPage
              darkMode={darkMode}
              onToggleTheme={() => setDarkMode((d) => !d)}
              health={health}
            />
          )}
        </main>
      </div>

      <ToastContainer
        toasts={toasts}
        onDismiss={(id) => setToasts((prev) => prev.filter((t) => t.id !== id))}
      />
    </div>
  );
}

export default App;
