/**
 * API client — thin fetch wrappers for every backend endpoint.
 *
 * Rules (AGENTS.md §11):
 *   - No agronomic equations in browser code.
 *   - Only consume derived backend values.
 *   - All endpoints are relative to vite proxy; no hard-coded origin needed.
 */

import type {
  DashboardSummary,
  FeatureImportance,
  HealthResponse,
  HistoryResponse,
  LatestDecision,
  ModelMetrics,
  ModelStatus,
  PredictionResponse,
  SimulationStatus,
  ZoneState,
} from './types';

const BASE = '/api/v1';

async function get<T>(path: string): Promise<T> {
  const r = await fetch(`${BASE}${path}`);
  if (!r.ok) throw new Error(`API ${path} → ${r.status}`);
  return r.json() as Promise<T>;
}

export async function startSimulation(scenario: string, seed = 42) {
  const r = await fetch(`${BASE}/simulation/start`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ scenario, seed }),
  });
  return r.json();
}

export async function pauseSimulation() {
  const r = await fetch(`${BASE}/simulation/pause`, { method: 'POST' });
  return r.json();
}

export async function resumeSimulation() {
  const r = await fetch(`${BASE}/simulation/resume`, { method: 'POST' });
  return r.json();
}

export async function stepSimulation(hours = 1) {
  const r = await fetch(`${BASE}/simulation/step`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ hours }),
  });
  return r.json();
}

export async function resetSimulation() {
  const r = await fetch(`${BASE}/simulation/reset`, { method: 'POST' });
  return r.json();
}

export const fetchSimulationStatus = () => get<SimulationStatus>('/simulation/status');
export const fetchScenarios        = () => get<{ count: number; scenarios: import('./types').ScenarioMeta[] }>('/simulation/scenarios');
export const fetchSummary          = () => get<DashboardSummary>('/dashboard/summary');
export const fetchZoneState        = (id: string) => get<ZoneState>(`/dashboard/zone/${id}`);
export const fetchDecision         = () => get<LatestDecision>('/dashboard/decision');
export const fetchHistory          = (limit = 48) => get<HistoryResponse>(`/dashboard/history?limit=${limit}`);
export const fetchModelStatus      = () => get<ModelStatus>('/model/status');
export const fetchModelMetrics     = () => get<ModelMetrics>('/model/metrics');
export const fetchFeatureImportance= () => get<FeatureImportance>('/model/features');
export const fetchPrediction       = () => get<PredictionResponse>('/model/prediction');
export const fetchHealth           = () => get<HealthResponse>('/health');
