/**
 * AquaSence AI — Shared API type contracts.
 *
 * These mirror the backend JSON shapes (docs/04_BACKEND_SCHEMA.docx §8).
 * The frontend NEVER recomputes agronomic values; it only reads backend outputs.
 */

export type SimStatus = 'idle' | 'running' | 'paused' | 'error';

export type ValveStateValue = 'OPEN' | 'CLOSED';

export type ZoneStatusKey =
  | 'normal'
  | 'irrigation_required'
  | 'predicted_irrigation'
  | 'irrigating'
  | 'verification'
  | 'warning'
  | 'fault'
  | 'stale';

// ──── /api/v1/simulation/status ────────────────────────────
export interface SimulationStatus {
  status: SimStatus;
  scenario: string | null;
  run_id: string | null;
  step_count: number;
  started_at: string | null;
  sim_time: string | null;
}

// ──── /api/v1/simulation/scenarios ────────────────────────
export interface ScenarioMeta {
  id: string;
  title: string;
  description: string;
  seed: number;
}

// ──── /api/v1/dashboard/summary ─────────────────────────────
export interface DashboardSummary {
  status: 'ok' | 'degraded';
  reason?: string;
  sim_status?: SimStatus;
  scenario?: string;
  run_id?: string;
  step_count?: number;
  sim_time?: string;
  data?: {
    zone_id: string;
    theta_current: number;
    theta_fc: number;
    theta_wp: number;
    valve_state: ValveStateValue;
    delivered_volume_this_step_l: number;
    cumulative_delivered_volume_l: number;
    delivery_anomaly: boolean;
    rainfall_mm: number;
    temperature_c: number;
    relative_humidity_pct: number;
    depletion_mm: number | null;
    raw_mm: number | null;
    et0_mm_day: number | null;
    kc: number | null;
    etc_mm_day: number | null;
  };
}

// ──── /api/v1/dashboard/zone/:id ───────────────────────────
export interface ZoneState {
  status: 'ok' | 'degraded';
  reason?: string;
  zone_id?: string;
  sim_time?: string;
  step_index?: number;
  scenario_id?: string;
  soil?: {
    theta_current: number;
    theta_fc: number;
    theta_wp: number;
    root_zone_depth_m: number;
  };
  environment?: {
    temperature_c: number;
    relative_humidity_pct: number;
    wind_m_s: number;
    radiation_mj_m2_day: number;
    rainfall_mm: number;
  };
  forecast?: {
    rainfall_next_24h_mm: number;
    temperature_mean_c: number;
    humidity_mean_pct: number;
    wind_mean_m_s: number;
  };
  hydraulic?: {
    valve_state: ValveStateValue;
    commanded_flow_l_min: number;
    actual_flow_l_min: number;
    commanded_pressure_bar: number;
    actual_pressure_bar: number;
    delivered_volume_this_step_l: number;
    cumulative_delivered_volume_l: number;
    delivery_anomaly: boolean;
    anomaly_codes?: string[];
    flow_ratio?: number;
  };
}

// ──── /api/v1/dashboard/decision ────────────────────────────
export interface LatestDecision {
  status: 'ok' | 'degraded';
  reason?: string;
  decision?: {
    triggered: boolean;
    predictive_warning: boolean;
    reason_code: string;
    net_irrigation_mm: number;
    gross_irrigation_mm: number;
    volume_l: number;
    runtime_min: number;
    safety_status: string;
    corrected_used: boolean;
  };
}

// ──── /api/v1/dashboard/history ─────────────────────────────
export interface HistoryEntry {
  step_index: number;
  sim_time: string;
  theta_current: number;
  valve_state: ValveStateValue;
  delivery_anomaly: boolean;
  rainfall_mm: number;
  depletion_mm: number | null;
}

export interface HistoryResponse {
  status: 'ok' | 'degraded';
  count: number;
  history: HistoryEntry[];
}

// ──── /api/v1/model/* ──────────────────────────────────────
export interface ValMetrics {
  mae: number;
  rmse: number;
  r2: number;
  bias?: number;
}

export interface ModelStatus {
  status: 'available' | 'unavailable';
  reason?: string;
  model_version?: string;
  trained_at?: string;
  n_features?: number;
  feature_names?: string[];
  validation_label?: string;
  artifact_path?: string;
  val_metrics?: ValMetrics;
  best_iteration?: number;
  train_rows?: number;
  val_rows?: number;
  data_source_label?: string;
  validation_claim?: string;
}

export interface ModelMetrics {
  status: 'ok' | 'unavailable';
  validation_label: string;
  model_version?: string;
  metrics?: {
    train?: Record<string, number>;
    validation?: Record<string, number>;
    test?: Record<string, number>;
  };
  best_iteration?: number;
  train_rows?: number;
  val_rows?: number;
  training_window?: Record<string, string>;
  validation_claim?: string;
}

export interface FeatureImportance {
  status: 'ok' | 'unavailable';
  model_version?: string;
  validation_label?: string;
  importance_type?: string;
  features?: Array<{ name: string; score: number }>;
}

export interface PredictionResponse {
  status: 'ok' | 'unavailable';
  reason?: string;
  prediction?: {
    physics_theta_24h: number;
    residual_correction: number;
    final_theta_24h: number;
    model_version?: string;
    quality?: string;
  };
  validation_label?: string;
}

// ──── /api/v1/health ───────────────────────────────────────
export interface HealthResponse {
  status: string;
  app_name: string;
  app_env: string;
  version: string;
  prototype_mode: string;
  database: string;
  simulation: SimulationStatus;
  model: { available: boolean; version: string | null };
  forecast: { available: boolean; issued_at: string | null };
}

// ──── WebSocket event types ─────────────────────────────────
export interface WsEvent {
  type: string;
  version: string;
  payload: Record<string, unknown>;
}
