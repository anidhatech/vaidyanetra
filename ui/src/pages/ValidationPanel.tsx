import { useCallback } from "react";
import {
  AlertTriangle,
  FileWarning,
  Copy,
  ShieldAlert,
} from "lucide-react";
import Header from "@/components/layout/Header";
import Card, { CardHeader } from "@/components/ui/Card";
import Badge from "@/components/ui/Badge";
import ProgressBar from "@/components/ui/ProgressBar";
import ConfidenceScore from "@/components/ui/ConfidenceScore";
import LoadingState from "@/components/ui/LoadingState";
import { useApi } from "@/hooks/useApi";
import { fetchValidation } from "@/api/mock";

const severityVariant = {
  critical: "critical" as const,
  warning: "warning" as const,
  info: "info" as const,
};

const saeLabels: Record<string, { badge: "critical" | "warning" | "info"; label: string }> = {
  fatal: { badge: "critical", label: "Fatal" },
  serious: { badge: "critical", label: "Serious" },
  non_serious: { badge: "info", label: "Non-Serious" },
};

export default function ValidationPanel() {
  const { data, loading } = useApi(useCallback(() => fetchValidation(), []));

  return (
    <div>
      <Header
        title="Validation"
        subtitle="Regulatory submission completeness and compliance checks"
      />

      <div className="space-y-6 p-6">
        {loading ? (
          <LoadingState message="Running validation pipeline..." />
        ) : data ? (
          <>
            {/* Score overview */}
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-4">
              <Card>
                <div className="flex items-center gap-4">
                  <ConfidenceScore
                    score={data.validationScore / 100}
                    label=""
                    size="lg"
                  />
                  <div>
                    <p className="text-xs font-medium text-navy-500 uppercase">
                      Validation Score
                    </p>
                    <p className="text-2xl font-bold text-navy-900">
                      {data.validationScore}%
                    </p>
                  </div>
                </div>
              </Card>
              <Card>
                <p className="text-xs font-medium text-navy-500 uppercase">
                  Completeness
                </p>
                <p className="mt-1 text-2xl font-bold text-navy-900">
                  {Math.round(data.completenessRatio * 100)}%
                </p>
                <ProgressBar
                  value={data.completenessRatio * 100}
                  size="sm"
                  color={data.completenessRatio >= 0.8 ? "green" : "amber"}
                />
              </Card>
              <Card>
                <p className="text-xs font-medium text-navy-500 uppercase">
                  Compliance Status
                </p>
                <div className="mt-2">
                  <Badge
                    variant={data.isCompliant ? "success" : "critical"}
                    size="md"
                  >
                    {data.isCompliant ? "Compliant" : "Non-Compliant"}
                  </Badge>
                </div>
              </Card>
              <Card>
                <p className="text-xs font-medium text-navy-500 uppercase">
                  Processing Time
                </p>
                <p className="mt-1 text-2xl font-bold text-navy-900">
                  {(data.processingTimeMs / 1000).toFixed(1)}s
                </p>
                <p className="text-xs text-navy-500">4 modules executed</p>
              </Card>
            </div>

            <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              {/* Missing fields */}
              <Card>
                <CardHeader
                  title="Missing Fields"
                  subtitle="Required and optional fields not found in submission"
                  action={
                    <Badge variant="warning" size="sm">
                      {data.missingFields.length} missing
                    </Badge>
                  }
                />
                <div className="space-y-2">
                  {data.missingFields.map((field, idx) => (
                    <div
                      key={idx}
                      className="flex items-center justify-between rounded-lg border border-border-subtle px-3 py-2.5"
                    >
                      <div className="flex items-center gap-3">
                        <FileWarning
                          className={`h-4 w-4 ${
                            field.severity === "critical"
                              ? "text-red-500"
                              : field.severity === "warning"
                              ? "text-amber-500"
                              : "text-blue-500"
                          }`}
                        />
                        <div>
                          <p className="text-sm font-medium text-navy-800">
                            {field.fieldName}
                          </p>
                          <p className="text-xs text-navy-500">
                            {field.section}
                            {field.required && " — Required"}
                          </p>
                        </div>
                      </div>
                      <Badge variant={severityVariant[field.severity]}>
                        {field.severity}
                      </Badge>
                    </div>
                  ))}
                </div>
              </Card>

              {/* SAE classification */}
              <Card>
                <CardHeader
                  title="SAE Severity Classification"
                  subtitle="DeBERTa-based adverse event classification"
                  action={
                    <Badge variant="critical" size="sm">
                      {data.saeClassifications.length} classified
                    </Badge>
                  }
                />
                <div className="space-y-3">
                  {data.saeClassifications.map((sae, idx) => {
                    const cfg = saeLabels[sae.label] || {
                      badge: "neutral" as const,
                      label: sae.label,
                    };
                    return (
                      <div
                        key={idx}
                        className="rounded-lg border border-border-subtle p-3"
                      >
                        <div className="flex items-center justify-between">
                          <div className="flex items-center gap-2">
                            <ShieldAlert
                              className={`h-4 w-4 ${
                                sae.label === "serious" || sae.label === "fatal"
                                  ? "text-red-500"
                                  : "text-blue-500"
                              }`}
                            />
                            <Badge variant={cfg.badge}>{cfg.label}</Badge>
                          </div>
                          <ConfidenceScore
                            score={sae.confidence}
                            label=""
                            size="sm"
                          />
                        </div>
                        <p className="mt-2 text-sm leading-relaxed text-navy-600">
                          {sae.flaggedText}
                        </p>
                      </div>
                    );
                  })}
                </div>
              </Card>
            </div>

            {/* Duplicate alerts */}
            {data.duplicateMatches.length > 0 && (
              <Card>
                <CardHeader
                  title="Duplicate Alerts"
                  subtitle="Semantically similar entries detected"
                  action={
                    <Badge variant="warning" size="sm">
                      {data.duplicateMatches.length} pairs
                    </Badge>
                  }
                />
                <div className="space-y-4">
                  {data.duplicateMatches.map((dup, idx) => (
                    <div
                      key={idx}
                      className="rounded-lg border border-amber-200 bg-amber-50/30 p-4"
                    >
                      <div className="mb-3 flex items-center justify-between">
                        <div className="flex items-center gap-2">
                          <Copy className="h-4 w-4 text-amber-600" />
                          <span className="text-sm font-medium text-amber-800">
                            Similarity: {Math.round(dup.similarityScore * 100)}%
                          </span>
                        </div>
                        <span className="text-xs text-navy-500">
                          Entries #{dup.entryAIndex} & #{dup.entryBIndex}
                        </span>
                      </div>
                      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                        <div className="rounded-md bg-white p-3">
                          <p className="mb-1 text-xs font-semibold text-navy-500 uppercase">
                            Entry A
                          </p>
                          <p className="text-sm text-navy-700">
                            {dup.entryAText}
                          </p>
                        </div>
                        <div className="rounded-md bg-white p-3">
                          <p className="mb-1 text-xs font-semibold text-navy-500 uppercase">
                            Entry B
                          </p>
                          <p className="text-sm text-navy-700">
                            {dup.entryBText}
                          </p>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </Card>
            )}
          </>
        ) : null}
      </div>
    </div>
  );
}
