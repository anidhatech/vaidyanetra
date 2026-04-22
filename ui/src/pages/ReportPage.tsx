import { useCallback } from "react";
import {
  Download,
  FileOutput,
  AlertTriangle,
  CheckCircle2,
  Printer,
} from "lucide-react";
import Header from "@/components/layout/Header";
import Card, { CardHeader } from "@/components/ui/Card";
import Badge from "@/components/ui/Badge";
import Button from "@/components/ui/Button";
import ConfidenceScore from "@/components/ui/ConfidenceScore";
import LoadingState from "@/components/ui/LoadingState";
import { useApi } from "@/hooks/useApi";
import { fetchReport } from "@/api/mock";

const severityColors = {
  critical: "critical" as const,
  major: "warning" as const,
  minor: "info" as const,
  observation: "neutral" as const,
};

const priorityColors = {
  high: "critical" as const,
  medium: "warning" as const,
  low: "info" as const,
};

export default function ReportPage() {
  const { data, loading } = useApi(useCallback(() => fetchReport(), []));

  return (
    <div>
      <Header
        title="Final Report"
        subtitle="Structured regulatory inspection report"
      />

      <div className="space-y-6 p-6">
        {loading ? (
          <LoadingState message="Generating structured report..." />
        ) : data ? (
          <>
            {/* Report header bar */}
            <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-border-subtle bg-surface-raised p-4 shadow-sm">
              <div className="flex items-center gap-3">
                <div className="rounded-lg bg-gov-blue/10 p-2.5">
                  <FileOutput className="h-5 w-5 text-gov-blue" />
                </div>
                <div>
                  <p className="text-sm font-semibold text-navy-800">
                    {data.reportId}
                  </p>
                  <p className="text-xs text-navy-500">
                    Generated{" "}
                    {new Date(data.generatedAt).toLocaleString("en-IN", {
                      dateStyle: "medium",
                      timeStyle: "short",
                    })}
                    {data.modelUsed && ` via ${data.modelUsed}`}
                  </p>
                </div>
              </div>
              <div className="flex items-center gap-3">
                {data.confidenceScore && (
                  <ConfidenceScore
                    score={data.confidenceScore}
                    label="Confidence"
                    size="sm"
                  />
                )}
                <Button variant="outline" size="sm" onClick={() => window.print()}>
                  <Printer className="h-4 w-4" />
                  Print
                </Button>
                <Button size="sm">
                  <Download className="h-4 w-4" />
                  Download PDF
                </Button>
              </div>
            </div>

            {/* Executive Summary */}
            <Card>
              <CardHeader title="1. Executive Summary" />
              <div className="grid grid-cols-1 gap-6 md:grid-cols-4">
                <div className="md:col-span-3">
                  {data.summary.facilityName && (
                    <div className="mb-3 flex flex-wrap gap-x-6 gap-y-1 text-sm">
                      <span>
                        <span className="font-semibold text-navy-700">Facility: </span>
                        <span className="text-navy-600">{data.summary.facilityName}</span>
                      </span>
                      {data.summary.inspectionDate && (
                        <span>
                          <span className="font-semibold text-navy-700">Date: </span>
                          <span className="text-navy-600">{data.summary.inspectionDate}</span>
                        </span>
                      )}
                      {data.summary.inspectorName && (
                        <span>
                          <span className="font-semibold text-navy-700">Inspector: </span>
                          <span className="text-navy-600">{data.summary.inspectorName}</span>
                        </span>
                      )}
                    </div>
                  )}
                  <p className="text-sm leading-relaxed text-navy-700">
                    {data.summary.overallAssessment}
                  </p>
                </div>
                <div className="flex flex-col items-center gap-2 rounded-lg border border-border-subtle p-4">
                  <span className="text-xs font-semibold text-navy-500 uppercase">
                    Compliance Score
                  </span>
                  <span
                    className={`text-3xl font-bold ${
                      (data.summary.complianceScore ?? 0) >= 75
                        ? "text-emerald-600"
                        : (data.summary.complianceScore ?? 0) >= 50
                        ? "text-amber-600"
                        : "text-red-600"
                    }`}
                  >
                    {data.summary.complianceScore?.toFixed(1)}%
                  </span>
                  <div className="flex gap-3 text-xs text-navy-500">
                    <span>{data.summary.totalObservations} obs</span>
                    <span>{data.summary.totalNonCompliances} NC</span>
                    <span className="text-red-600">
                      {data.summary.criticalFindings} critical
                    </span>
                  </div>
                </div>
              </div>
            </Card>

            {/* Observations */}
            <Card>
              <CardHeader
                title="2. Observations"
                action={
                  <Badge variant="info">{data.observations.length} items</Badge>
                }
              />
              <div className="space-y-3">
                {data.observations.map((obs) => (
                  <div
                    key={obs.observationId}
                    className="rounded-lg border border-border-subtle p-4"
                  >
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-semibold text-navy-400">
                        {obs.observationId}
                      </span>
                      <Badge variant="neutral">{obs.category}</Badge>
                    </div>
                    <p className="mt-2 text-sm leading-relaxed text-navy-700">
                      {obs.description}
                    </p>
                    {(obs.location || obs.evidence) && (
                      <div className="mt-2 flex flex-wrap gap-x-4 text-xs text-navy-500">
                        {obs.location && (
                          <span>
                            <span className="font-semibold">Location:</span>{" "}
                            {obs.location}
                          </span>
                        )}
                        {obs.evidence && (
                          <span>
                            <span className="font-semibold">Evidence:</span>{" "}
                            {obs.evidence}
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </Card>

            {/* Non-compliances */}
            <Card>
              <CardHeader
                title="3. Non-Compliance Findings"
                action={
                  <Badge variant="critical">
                    {data.nonCompliances.length} findings
                  </Badge>
                }
              />
              <div className="space-y-3">
                {data.nonCompliances.map((nc) => (
                  <div
                    key={nc.findingId}
                    className={`rounded-lg border p-4 ${
                      nc.severity === "critical"
                        ? "border-red-200 bg-red-50/30"
                        : nc.severity === "major"
                        ? "border-amber-200 bg-amber-50/30"
                        : "border-border-subtle"
                    }`}
                  >
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-semibold text-navy-400">
                        {nc.findingId}
                      </span>
                      <Badge variant={severityColors[nc.severity]}>
                        {nc.severity.toUpperCase()}
                      </Badge>
                      {nc.severity === "critical" && (
                        <AlertTriangle className="h-4 w-4 text-red-500" />
                      )}
                    </div>
                    <p className="mt-2 text-sm leading-relaxed text-navy-700">
                      {nc.description}
                    </p>
                    <div className="mt-2 space-y-1 text-xs text-navy-500">
                      {nc.regulationReference && (
                        <p>
                          <span className="font-semibold">Regulation:</span>{" "}
                          {nc.regulationReference}
                        </p>
                      )}
                      {nc.evidence && (
                        <p>
                          <span className="font-semibold">Evidence:</span>{" "}
                          {nc.evidence}
                        </p>
                      )}
                      {nc.requiredAction && (
                        <p className="font-medium text-gov-blue">
                          <span className="font-semibold">Required Action:</span>{" "}
                          {nc.requiredAction}
                        </p>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </Card>

            {/* Recommendations */}
            <Card>
              <CardHeader
                title="4. Recommendations"
                action={
                  <Badge variant="success">
                    {data.recommendations.length} items
                  </Badge>
                }
              />
              <div className="space-y-3">
                {data.recommendations.map((rec) => (
                  <div
                    key={rec.recommendationId}
                    className="flex items-start gap-3 rounded-lg border border-border-subtle p-4"
                  >
                    <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-emerald-500" />
                    <div className="flex-1">
                      <div className="flex items-center gap-2">
                        <span className="text-xs font-semibold text-navy-400">
                          {rec.recommendationId}
                        </span>
                        <Badge variant={priorityColors[rec.priority]}>
                          {rec.priority}
                        </Badge>
                        {rec.timeline && (
                          <span className="text-xs text-navy-500">
                            Timeline: {rec.timeline}
                          </span>
                        )}
                      </div>
                      <p className="mt-1 text-sm leading-relaxed text-navy-700">
                        {rec.description}
                      </p>
                    </div>
                  </div>
                ))}
              </div>
            </Card>
          </>
        ) : null}
      </div>
    </div>
  );
}
