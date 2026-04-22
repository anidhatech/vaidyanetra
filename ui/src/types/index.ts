// ── Auth types ──────────────────────────────────────────────────────

export type UserRole = "admin" | "regulatory_officer" | "reviewer" | "auditor";

export interface AuthUser {
  id: string;
  email: string;
  full_name: string;
  role: UserRole;
  is_active: boolean;
  created_at: string;
}

export interface TokenResponse {
  access_token: string;
  refresh_token: string;
  token_type: string;
  expires_in: number;
}

export interface LoginCredentials {
  email: string;
  password: string;
}

// ── Workflow types ──────────────────────────────────────────────────

export type WorkflowStage =
  | "upload"
  | "anonymize"
  | "summarize"
  | "validate"
  | "compare"
  | "report";

export type StageStatus = "pending" | "processing" | "completed" | "error";

export interface WorkflowState {
  currentStage: WorkflowStage;
  stages: Record<WorkflowStage, StageStatus>;
  documentId: string | null;
}

export interface UploadedDocument {
  id: string;
  name: string;
  size: number;
  type: string;
  uploadedAt: string;
  status: StageStatus;
}

export interface PIIEntity {
  text: string;
  label: string;
  start: number;
  end: number;
  confidence: number;
}

export interface AnonymizationResult {
  originalText: string;
  anonymizedText: string;
  entities: PIIEntity[];
  entityCount: number;
  processingTimeMs: number;
}

export interface SummarySection {
  title: string;
  content: string;
  confidence: number;
}

export interface SummarizationResult {
  summary: string;
  keyFindings: SummarySection[];
  riskIndicators: SummarySection[];
  recommendations: SummarySection[];
  confidenceScore: number;
  processingTimeMs: number;
}

export interface MissingField {
  fieldName: string;
  section: string;
  required: boolean;
  severity: "critical" | "warning" | "info";
}

export interface SAEClassification {
  label: string;
  confidence: number;
  flaggedText: string;
}

export interface DuplicateMatch {
  entryAIndex: number;
  entryAText: string;
  entryBIndex: number;
  entryBText: string;
  similarityScore: number;
}

export interface ValidationResult {
  missingFields: MissingField[];
  saeClassifications: SAEClassification[];
  duplicateMatches: DuplicateMatch[];
  validationScore: number;
  completenessRatio: number;
  isCompliant: boolean;
  processingTimeMs: number;
}

export interface DiffEntry {
  type: "added" | "removed" | "modified" | "unchanged";
  sourceText: string;
  targetText: string;
  lineNumber: number;
  significance: number;
}

export interface ComparisonResult {
  diffs: DiffEntry[];
  similarityScore: number;
  totalChanges: number;
  additions: number;
  deletions: number;
  modifications: number;
  processingTimeMs: number;
}

export interface ReportSection {
  title: string;
  content: string;
}

export interface StructuredReport {
  reportId: string;
  generatedAt: string;
  summary: {
    facilityName: string | null;
    inspectionDate: string | null;
    inspectorName: string | null;
    overallAssessment: string;
    totalObservations: number;
    totalNonCompliances: number;
    criticalFindings: number;
    complianceScore: number | null;
  };
  observations: Array<{
    observationId: string;
    category: string;
    description: string;
    location: string | null;
    evidence: string | null;
  }>;
  nonCompliances: Array<{
    findingId: string;
    description: string;
    severity: "critical" | "major" | "minor" | "observation";
    regulationReference: string | null;
    evidence: string | null;
    requiredAction: string | null;
  }>;
  recommendations: Array<{
    recommendationId: string;
    description: string;
    priority: "high" | "medium" | "low";
    timeline: string | null;
  }>;
  modelUsed: string | null;
  confidenceScore: number | null;
  processingTimeMs: number | null;
}

export interface AuditLogEntry {
  id: string;
  timestamp: string;
  action: string;
  stage: WorkflowStage;
  user: string;
  details: string;
  status: "success" | "failure" | "info";
}
