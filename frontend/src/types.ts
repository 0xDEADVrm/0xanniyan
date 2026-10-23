export type AcquisitionResponse = {
  evidence_id: string;
  original_filename: string;
  sha256: string;
  size_bytes: number;
  media_type: string;
  acquired_at: string;
  audit_sequence: number;
  status: "acquired";
  analysis_status: "pending" | "complete";
  anchor_synced: boolean;
};

export type EvidenceIntegrityResponse = {
  evidence_id: string;
  intact: boolean;
  file_exists: boolean;
  expected_sha256: string;
  actual_sha256: string | null;
  acquisition_event_sha256: string | null;
  audit_sequence: number;
  status: "verified" | "integrity_mismatch";
};

export type Finding = {
  finding_id: string;
  evidence_id: string;
  location: Record<string, unknown>;
  modality: "image" | "video" | "audio" | "metadata";
  detector: string;
  category: string;
  severity: "info" | "low" | "medium" | "high";
  status: "suspicious_indicator" | "inconsistency" | "no_anomaly_detected" | "inconclusive";
  observations: string[];
  limitations: string[];
  confidence_rationale?: string | null;
  alternative_explanations: string[];
  recommended_action?: string | null;
  score?: number | null;
  score_type?: "rule_based_indicator" | "model_score" | "calibrated_probability" | null;
};

export type AnalysisResponse = {
  evidence_id: string;
  kind: "image" | "video";
  findings: Finding[];
  findings_sha256: string;
  artifacts: Record<string, string>;
  audit_sequence: number;
};

export type FindingsResponse = {
  evidence_id: string;
  kind: string;
  findings_sha256: string;
  audit_sequence: number;
  findings: Finding[];
};

export type ClockSpec = {
  clock_id: string;
  description: string;
  utc_offset_minutes: number | null;
  uncertainty_s: number | null;
  synchronized_to: string | null;
  asserted_by: string;
};

export type EventLink = {
  link_id: string;
  subject_evidence_id: string;
  reference_evidence_id: string;
  relation: "captured_during" | "same_instant";
  asserted_by: string;
  basis: string;
};

export type CorrelationResult = {
  correlation_id: string;
  outcome: "temporally_consistent" | "contradiction_candidate" | "not_comparable";
  relation: string;
  link: EventLink | null;
  subject: Record<string, unknown> | null;
  reference: Record<string, unknown> | null;
  reasons: string[];
  computed: Record<string, unknown>;
  clock_assumptions: string[];
  supporting_findings: Finding[];
  alternative_explanations: string[];
  limitations: string[];
  audit_references: Array<Record<string, unknown>>;
  verdict_policy: string;
};

export type CorrelationResponse = {
  result: CorrelationResult;
  digest: string;
  finding: Finding;
  graph: Record<string, unknown>;
};

export type AuditVerification = {
  valid: boolean;
  event_count: number;
  [key: string]: unknown;
};
