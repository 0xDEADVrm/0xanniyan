import type {
  AcquisitionResponse, AnalysisResponse, AuditVerification, CorrelationResponse,
  CorrelationResult, EvidenceIntegrityResponse, FindingsResponse, ClockSpec, EventLink,
} from './types';

const API_BASE_URL = ((import.meta as ImportMeta & { env?: { VITE_API_BASE_URL?: string } })
  .env?.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000').replace(/\/$/, '');

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init);
  } catch {
    throw new Error(`Cannot reach the API at ${API_BASE_URL}. Start the backend and check VITE_API_BASE_URL.`);
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({})) as { detail?: unknown };
    const detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail ?? `HTTP ${response.status}`);
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export function getHealth(): Promise<{ status: string; service: string }> {
  return request('/health');
}

export function listEvidence(): Promise<AcquisitionResponse[]> {
  return request('/api/v1/evidence');
}

export function uploadEvidence(file: File): Promise<AcquisitionResponse> {
  const form = new FormData();
  form.append('file', file);
  return request('/api/v1/evidence', { method: 'POST', body: form });
}

export function verifyEvidence(evidenceId: string): Promise<EvidenceIntegrityResponse> {
  return request(`/api/v1/evidence/${encodeURIComponent(evidenceId)}/verify`);
}

export function analyzeEvidence(evidenceId: string): Promise<AnalysisResponse> {
  return request(`/api/v1/evidence/${encodeURIComponent(evidenceId)}/analyze`, { method: 'POST' });
}

export function getFindings(evidenceId: string): Promise<FindingsResponse> {
  return request(`/api/v1/evidence/${encodeURIComponent(evidenceId)}/findings`);
}

export function createCorrelation(payload: {
  subject_evidence_id: string;
  reference_evidence_id: string;
  link: EventLink | null;
  subject_clock: ClockSpec;
  reference_clock: ClockSpec;
  assumed_date: string | null;
  stated_tolerance_s: number;
}): Promise<CorrelationResponse> {
  return request('/api/v1/correlations', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
  });
}

export function getCorrelation(id: string): Promise<CorrelationResponse> {
  return request(`/api/v1/correlations/${encodeURIComponent(id)}`);
}

export function verifyAudit(): Promise<AuditVerification> {
  return request('/api/v1/audit/verify');
}

export type { CorrelationResult };
