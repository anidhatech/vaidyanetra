import type {
  AnonymizationResult,
  AuditLogEntry,
  ComparisonResult,
  StructuredReport,
  SummarizationResult,
  ValidationResult,
} from "@/types";

const delay = (ms: number) => new Promise((r) => setTimeout(r, ms));

export async function uploadDocument(
  file: File,
  onProgress: (pct: number) => void
): Promise<{ documentId: string }> {
  for (let i = 0; i <= 100; i += 8) {
    await delay(120);
    onProgress(Math.min(i, 100));
  }
  return { documentId: `DOC-${Date.now().toString(36).toUpperCase()}` };
}

export async function fetchAnonymization(): Promise<AnonymizationResult> {
  await delay(900);
  return {
    originalText: `Patient Name: Rajesh Kumar Singh
Date of Birth: 15/03/1978
Aadhaar Number: 4832 7291 6548
Hospital: AIIMS New Delhi, Ward 12B
Contact: +91 98765 43210
Email: rajesh.singh@email.com

Chief Complaint: The patient presented with persistent chest pain (NYHA Class III) for the past 2 weeks.
History: Known case of Type 2 Diabetes Mellitus since 2015. Currently on Metformin 500mg BD and Glimepiride 2mg OD.
Previous admission at Safdarjung Hospital on 12/01/2024 for diabetic ketoacidosis.

Attending Physician: Dr. Meera Sharma (Reg. No. DMC-28451)
Diagnosis: Unstable Angina with underlying diabetic cardiomyopathy.
Prescribed: Tab Aspirin 150mg, Tab Atorvastatin 40mg, Inj Enoxaparin 60mg SC BD.

Follow-up scheduled with Dr. Sharma on 28/02/2024 at Cardiology OPD, Room 405.`,
    anonymizedText: `Patient Name: [PERSON_1]
Date of Birth: [DOB_1]
Aadhaar Number: [AADHAAR_1]
Hospital: [FACILITY_1], [LOCATION_1]
Contact: [PHONE_1]
Email: [EMAIL_1]

Chief Complaint: The patient presented with persistent chest pain (NYHA Class III) for the past 2 weeks.
History: Known case of Type 2 Diabetes Mellitus since 2015. Currently on Metformin 500mg BD and Glimepiride 2mg OD.
Previous admission at [FACILITY_2] on [DATE_1] for diabetic ketoacidosis.

Attending Physician: [PERSON_2] (Reg. No. [REG_ID_1])
Diagnosis: Unstable Angina with underlying diabetic cardiomyopathy.
Prescribed: Tab Aspirin 150mg, Tab Atorvastatin 40mg, Inj Enoxaparin 60mg SC BD.

Follow-up scheduled with [PERSON_2] on [DATE_2] at Cardiology OPD, [LOCATION_2].`,
    entities: [
      { text: "Rajesh Kumar Singh", label: "PERSON", start: 14, end: 33, confidence: 0.98 },
      { text: "15/03/1978", label: "DOB", start: 50, end: 60, confidence: 0.97 },
      { text: "4832 7291 6548", label: "AADHAAR", start: 78, end: 92, confidence: 0.99 },
      { text: "AIIMS New Delhi", label: "FACILITY", start: 104, end: 119, confidence: 0.96 },
      { text: "Ward 12B", label: "LOCATION", start: 121, end: 129, confidence: 0.91 },
      { text: "+91 98765 43210", label: "PHONE", start: 140, end: 155, confidence: 0.99 },
      { text: "rajesh.singh@email.com", label: "EMAIL", start: 163, end: 185, confidence: 0.99 },
      { text: "Safdarjung Hospital", label: "FACILITY", start: 398, end: 417, confidence: 0.95 },
      { text: "12/01/2024", label: "DATE", start: 421, end: 431, confidence: 0.96 },
      { text: "Dr. Meera Sharma", label: "PERSON", start: 478, end: 494, confidence: 0.97 },
      { text: "DMC-28451", label: "REG_ID", start: 505, end: 514, confidence: 0.93 },
      { text: "Dr. Sharma", label: "PERSON", start: 664, end: 674, confidence: 0.95 },
      { text: "28/02/2024", label: "DATE", start: 678, end: 688, confidence: 0.96 },
      { text: "Room 405", label: "LOCATION", start: 713, end: 721, confidence: 0.88 },
    ],
    entityCount: 14,
    processingTimeMs: 342,
  };
}

export async function fetchSummarization(): Promise<SummarizationResult> {
  await delay(1100);
  return {
    summary:
      "Inspection of District Hospital, Varanasi revealed multiple compliance gaps in pharmaceutical storage, biomedical waste management, and patient record keeping. Critical deficiencies noted in cold chain maintenance for vaccines and controlled substance documentation. Overall facility infrastructure is adequate but requires immediate attention to drug storage protocols and staff training on updated CDSCO guidelines.",
    keyFindings: [
      {
        title: "Drug Storage Non-Compliance",
        content:
          "Temperature monitoring logs for the pharmacy cold room showed readings above 8°C on 12 of the past 30 days, violating Schedule M requirements. Three batches of insulin were found stored at ambient temperature.",
        confidence: 0.94,
      },
      {
        title: "Biomedical Waste Segregation Failure",
        content:
          "Yellow and red category waste found commingled in 3 of 8 ward collection points. Needle destruction device in OT-2 was non-functional for the past 2 weeks.",
        confidence: 0.91,
      },
      {
        title: "Incomplete Adverse Event Reporting",
        content:
          "Review of 45 patient files from the past quarter revealed 8 potential adverse drug reactions that were not reported through the PvPI (Pharmacovigilance Programme of India) mechanism.",
        confidence: 0.87,
      },
    ],
    riskIndicators: [
      {
        title: "Patient Safety Risk — High",
        content:
          "Compromised cold chain for temperature-sensitive biologicals including vaccines and insulin poses direct patient safety risk. Immediate corrective action required.",
        confidence: 0.96,
      },
      {
        title: "Regulatory Non-Compliance — Critical",
        content:
          "Controlled substance register (Schedule H1) has 14 entries without prescriber signatures. This constitutes a violation under the Drugs and Cosmetics Act, 1940.",
        confidence: 0.93,
      },
      {
        title: "Infection Control Gap — Moderate",
        content:
          "Biomedical waste segregation failures increase risk of healthcare-associated infections and violate BMW Management Rules, 2016.",
        confidence: 0.89,
      },
    ],
    recommendations: [
      {
        title: "Immediate: Cold Chain Remediation",
        content:
          "Install continuous digital temperature monitoring with SMS alerts for all cold storage units. Conduct inventory audit of all temperature-sensitive medications within 48 hours.",
        confidence: 0.92,
      },
      {
        title: "Short-term: Staff Retraining",
        content:
          "Mandatory refresher training on Schedule M compliance, BMW segregation protocols, and PvPI adverse event reporting for all clinical and pharmacy staff within 30 days.",
        confidence: 0.90,
      },
      {
        title: "Medium-term: Digital Record Keeping",
        content:
          "Transition controlled substance registers to electronic format with mandatory digital signatures to ensure traceability and prevent documentation gaps.",
        confidence: 0.85,
      },
    ],
    confidenceScore: 0.91,
    processingTimeMs: 2847,
  };
}

export async function fetchValidation(): Promise<ValidationResult> {
  await delay(800);
  return {
    missingFields: [
      { fieldName: "Batch Number", section: "Drug Details", required: true, severity: "critical" },
      { fieldName: "Expiry Date", section: "Drug Details", required: true, severity: "critical" },
      { fieldName: "Manufacturer License No.", section: "Manufacturer Info", required: true, severity: "critical" },
      { fieldName: "Onset Date of Reaction", section: "Adverse Event", required: true, severity: "warning" },
      { fieldName: "Reporter Qualification", section: "Reporter Details", required: false, severity: "warning" },
      { fieldName: "Dechallenge Outcome", section: "Causality Assessment", required: false, severity: "info" },
      { fieldName: "Rechallenge Information", section: "Causality Assessment", required: false, severity: "info" },
      { fieldName: "Concomitant Medications", section: "Patient History", required: false, severity: "warning" },
    ],
    saeClassifications: [
      { label: "serious", confidence: 0.92, flaggedText: "Patient required hospitalization for 5 days due to severe hepatotoxicity following administration of the suspect drug." },
      { label: "serious", confidence: 0.88, flaggedText: "Elevated liver enzymes (ALT > 10x ULN) necessitated discontinuation and intervention with N-acetylcysteine." },
      { label: "non_serious", confidence: 0.79, flaggedText: "Mild skin rash observed on day 3 of treatment, resolved spontaneously within 48 hours without intervention." },
    ],
    duplicateMatches: [
      {
        entryAIndex: 3,
        entryAText: "Patient developed severe hepatotoxicity on day 7 of therapy requiring immediate hospitalization.",
        entryBIndex: 12,
        entryBText: "Severe hepatotoxic reaction observed 7 days after initiating treatment, leading to emergency admission.",
        similarityScore: 0.94,
      },
      {
        entryAIndex: 8,
        entryAText: "Tab Paracetamol 500mg QID prescribed as concomitant medication.",
        entryBIndex: 15,
        entryBText: "Concomitant: Paracetamol 500mg four times daily.",
        similarityScore: 0.91,
      },
    ],
    validationScore: 62.4,
    completenessRatio: 0.71,
    isCompliant: false,
    processingTimeMs: 1523,
  };
}

export async function fetchComparison(): Promise<ComparisonResult> {
  await delay(1000);
  return {
    diffs: [
      { type: "unchanged", sourceText: "SECTION 1: FACILITY INFORMATION", targetText: "SECTION 1: FACILITY INFORMATION", lineNumber: 1, significance: 0 },
      { type: "unchanged", sourceText: "District Hospital, Varanasi — License No. DH/UP/VNS/2019/1847", targetText: "District Hospital, Varanasi — License No. DH/UP/VNS/2019/1847", lineNumber: 2, significance: 0 },
      { type: "modified", sourceText: "Last inspection date: 15/06/2023", targetText: "Last inspection date: 22/01/2024", lineNumber: 3, significance: 0.6 },
      { type: "unchanged", sourceText: "", targetText: "", lineNumber: 4, significance: 0 },
      { type: "unchanged", sourceText: "SECTION 2: DRUG STORAGE CONDITIONS", targetText: "SECTION 2: DRUG STORAGE CONDITIONS", lineNumber: 5, significance: 0 },
      { type: "modified", sourceText: "Cold storage temperature: Maintained at 2-8°C. Logs reviewed — compliant.", targetText: "Cold storage temperature: Readings exceeded 8°C on 12 of 30 days. Three insulin batches stored at ambient temperature.", lineNumber: 6, significance: 0.95 },
      { type: "added", sourceText: "", targetText: "CRITICAL: Continuous temperature monitoring system non-functional since 05/01/2024.", lineNumber: 7, significance: 0.98 },
      { type: "modified", sourceText: "Schedule H1 register: All entries complete with prescriber signatures.", targetText: "Schedule H1 register: 14 entries found without prescriber signatures. Last audit trail gap: 3 days.", lineNumber: 8, significance: 0.92 },
      { type: "unchanged", sourceText: "", targetText: "", lineNumber: 9, significance: 0 },
      { type: "unchanged", sourceText: "SECTION 3: BIOMEDICAL WASTE MANAGEMENT", targetText: "SECTION 3: BIOMEDICAL WASTE MANAGEMENT", lineNumber: 10, significance: 0 },
      { type: "removed", sourceText: "All BMW collection points audited — segregation protocols followed.", targetText: "", lineNumber: 11, significance: 0.7 },
      { type: "added", sourceText: "", targetText: "BMW segregation failure noted in 3 of 8 ward collection points. Yellow and red category waste commingled.", lineNumber: 12, significance: 0.88 },
      { type: "added", sourceText: "", targetText: "Needle destruction device in OT-2 non-functional for 2 weeks.", lineNumber: 13, significance: 0.82 },
      { type: "unchanged", sourceText: "", targetText: "", lineNumber: 14, significance: 0 },
      { type: "unchanged", sourceText: "SECTION 4: ADVERSE EVENT REPORTING", targetText: "SECTION 4: ADVERSE EVENT REPORTING", lineNumber: 15, significance: 0 },
      { type: "modified", sourceText: "PvPI reporting: Compliant. No unreported ADRs identified.", targetText: "PvPI reporting: 8 potential ADRs identified in 45 patient files that were not reported through the PvPI mechanism.", lineNumber: 16, significance: 0.97 },
    ],
    similarityScore: 0.42,
    totalChanges: 8,
    additions: 3,
    deletions: 1,
    modifications: 4,
    processingTimeMs: 1876,
  };
}

export async function fetchReport(): Promise<StructuredReport> {
  await delay(1200);
  return {
    reportId: "RPT-VNS-2024-0847",
    generatedAt: new Date().toISOString(),
    summary: {
      facilityName: "District Hospital, Varanasi",
      inspectionDate: "22/01/2024",
      inspectorName: "Dr. Anita Verma, Drug Inspector, CDSCO East Zone",
      overallAssessment:
        "The facility demonstrates adequate infrastructure but has significant compliance gaps in pharmaceutical storage, biomedical waste management, and pharmacovigilance reporting. Critical deficiencies in cold chain maintenance pose direct patient safety risks. Immediate corrective actions are required in drug storage and controlled substance documentation. The facility's overall compliance score is 58.5%, which falls below the minimum acceptable threshold of 75%.",
      totalObservations: 6,
      totalNonCompliances: 5,
      criticalFindings: 2,
      complianceScore: 58.5,
    },
    observations: [
      { observationId: "OBS-001", category: "Drug Storage", description: "Cold room temperature excursions documented on 12 of 30 reviewed days. Continuous monitoring system offline since 05/01/2024.", location: "Main Pharmacy, Cold Room B", evidence: "Temperature log printouts reviewed; digital system error logs obtained." },
      { observationId: "OBS-002", category: "Drug Storage", description: "Three batches of Insulin Glargine (100 IU/mL) found stored at ambient temperature (~25°C) instead of required 2-8°C.", location: "Main Pharmacy, Shelf C3", evidence: "Batch numbers: INS-2024-441, INS-2024-442, INS-2024-443. Photographs taken." },
      { observationId: "OBS-003", category: "Documentation", description: "Schedule H1 controlled substance register contains 14 entries without prescriber signatures across a 3-day period (18-20 January 2024).", location: "Main Pharmacy", evidence: "Register pages 47-49 photocopied." },
      { observationId: "OBS-004", category: "Waste Management", description: "Yellow and red category biomedical waste found commingled in collection bins at three ward-level collection points.", location: "Wards 3A, 5B, and ICU", evidence: "Photographic evidence collected at each location." },
      { observationId: "OBS-005", category: "Equipment", description: "Needle destruction device in OT-2 non-functional. Staff reported breakdown 2 weeks prior; no work order raised for repair.", location: "Operation Theatre 2", evidence: "Equipment serial number: ND-2019-0234. Maintenance log reviewed." },
      { observationId: "OBS-006", category: "Pharmacovigilance", description: "Review of 45 patient files from Q4 2023 identified 8 potential adverse drug reactions not reported through PvPI.", location: "Medical Records Department", evidence: "Patient file numbers provided under separate confidential cover." },
    ],
    nonCompliances: [
      { findingId: "NC-001", description: "Failure to maintain cold chain integrity for temperature-sensitive biologicals including vaccines and insulin.", severity: "critical", regulationReference: "Schedule M, Part I, Section 10.4 — Storage requirements for drugs requiring cold chain", evidence: "Temperature logs showing excursions; insulin batches at ambient temperature.", requiredAction: "Immediate quarantine of affected stock. Install continuous digital monitoring with alerts within 7 days." },
      { findingId: "NC-002", description: "Controlled substance register entries without mandatory prescriber signatures.", severity: "critical", regulationReference: "Drugs and Cosmetics Act, 1940, Rule 65(11) — Schedule H1 Record Maintenance", evidence: "14 unsigned entries in Schedule H1 register.", requiredAction: "Obtain retrospective signatures within 48 hours. Implement digital signature workflow." },
      { findingId: "NC-003", description: "Improper segregation of biomedical waste at source.", severity: "major", regulationReference: "Bio-Medical Waste Management Rules, 2016, Schedule I, Category 1-4", evidence: "Commingled waste in 3 of 8 collection points.", requiredAction: "Immediate re-segregation. Mandatory staff training within 15 days." },
      { findingId: "NC-004", description: "Non-functional needle destruction device with no corrective action initiated.", severity: "major", regulationReference: "BMW Management Rules, 2016, Rule 4(b) — Pre-treatment requirements", evidence: "Device non-functional for 14 days without work order.", requiredAction: "Repair or replace within 7 days. Ensure backup device availability." },
      { findingId: "NC-005", description: "Failure to report suspected adverse drug reactions through the national pharmacovigilance program.", severity: "major", regulationReference: "PvPI Guidelines, Section 4.2 — Mandatory reporting by healthcare facilities", evidence: "8 unreported potential ADRs identified in Q4 2023 patient files.", requiredAction: "Submit retrospective reports within 15 days. Designate PvPI nodal officer." },
    ],
    recommendations: [
      { recommendationId: "REC-001", description: "Install IoT-enabled continuous temperature monitoring system with SMS/email alerts for all cold storage units. Minimum: 2 sensors per unit with 15-minute logging intervals.", priority: "high", timeline: "7 days" },
      { recommendationId: "REC-002", description: "Conduct mandatory refresher training for all pharmacy, nursing, and housekeeping staff on Schedule M compliance, BMW segregation, and PvPI reporting protocols.", priority: "high", timeline: "30 days" },
      { recommendationId: "REC-003", description: "Transition controlled substance registers to electronic format with biometric authentication for dispensing entries.", priority: "medium", timeline: "90 days" },
      { recommendationId: "REC-004", description: "Appoint a dedicated Pharmacovigilance nodal officer and establish a monthly ADR review committee.", priority: "medium", timeline: "30 days" },
      { recommendationId: "REC-005", description: "Implement preventive maintenance schedule for all biomedical waste management equipment with quarterly compliance audits.", priority: "low", timeline: "60 days" },
    ],
    modelUsed: "llama-3",
    confidenceScore: 0.91,
    processingTimeMs: 4235,
  };
}

export async function fetchAuditLog(): Promise<AuditLogEntry[]> {
  await delay(400);
  const now = Date.now();
  return [
    { id: "AUD-001", timestamp: new Date(now - 3600000 * 2).toISOString(), action: "Document uploaded", stage: "upload", user: "Dr. Anita Verma", details: "File: inspection_varanasi_jan2024.pdf (2.4 MB)", status: "success" },
    { id: "AUD-002", timestamp: new Date(now - 3600000 * 1.8).toISOString(), action: "Anonymization started", stage: "anonymize", user: "System", details: "Processing document DOC-VNS2024 with NER pipeline", status: "info" },
    { id: "AUD-003", timestamp: new Date(now - 3600000 * 1.7).toISOString(), action: "Anonymization completed", stage: "anonymize", user: "System", details: "14 PII entities detected and masked in 342ms", status: "success" },
    { id: "AUD-004", timestamp: new Date(now - 3600000 * 1.5).toISOString(), action: "Summarization started", stage: "summarize", user: "System", details: "BigBird-PEGASUS model with LLaMA refinement", status: "info" },
    { id: "AUD-005", timestamp: new Date(now - 3600000 * 1.2).toISOString(), action: "Summarization completed", stage: "summarize", user: "System", details: "3 key findings, 3 risk indicators extracted. Confidence: 91%", status: "success" },
    { id: "AUD-006", timestamp: new Date(now - 3600000).toISOString(), action: "Validation completed", stage: "validate", user: "System", details: "Score: 62.4%. 8 missing fields, 3 SAE classifications, 2 duplicates", status: "success" },
    { id: "AUD-007", timestamp: new Date(now - 3600000 * 0.8).toISOString(), action: "Comparison completed", stage: "compare", user: "System", details: "8 changes detected. Similarity: 42%. 2 critical changes identified", status: "success" },
    { id: "AUD-008", timestamp: new Date(now - 3600000 * 0.5).toISOString(), action: "Report generated", stage: "report", user: "System", details: "RPT-VNS-2024-0847 generated via LLaMA-3. Compliance score: 58.5%", status: "success" },
    { id: "AUD-009", timestamp: new Date(now - 3600000 * 0.3).toISOString(), action: "PDF exported", stage: "report", user: "Dr. Anita Verma", details: "Report downloaded as PDF for regulatory submission", status: "success" },
    { id: "AUD-010", timestamp: new Date(now - 3600000 * 0.1).toISOString(), action: "Report reviewed", stage: "report", user: "Dr. Anita Verma", details: "Report marked as reviewed and ready for submission to CDSCO", status: "success" },
  ];
}
