import { useCallback } from "react";
import {
  ScrollText,
  CheckCircle2,
  XCircle,
  Info,
} from "lucide-react";
import Header from "@/components/layout/Header";
import Card, { CardHeader } from "@/components/ui/Card";
import Badge from "@/components/ui/Badge";
import LoadingState from "@/components/ui/LoadingState";
import { useApi } from "@/hooks/useApi";
import { fetchAuditLog } from "@/api/mock";
import type { AuditLogEntry, WorkflowStage } from "@/types";

const stageLabels: Record<WorkflowStage, string> = {
  upload: "Upload",
  anonymize: "Anonymize",
  summarize: "Summarize",
  validate: "Validate",
  compare: "Compare",
  report: "Report",
};

const statusIcons: Record<AuditLogEntry["status"], React.ReactNode> = {
  success: <CheckCircle2 className="h-4 w-4 text-emerald-500" />,
  failure: <XCircle className="h-4 w-4 text-red-500" />,
  info: <Info className="h-4 w-4 text-blue-500" />,
};

function formatTime(iso: string): string {
  const d = new Date(iso);
  return d.toLocaleString("en-IN", {
    dateStyle: "medium",
    timeStyle: "medium",
  });
}

export default function AuditLog() {
  const { data, loading } = useApi(useCallback(() => fetchAuditLog(), []));

  return (
    <div>
      <Header
        title="Audit Log"
        subtitle="Complete processing activity trail"
      />

      <div className="p-6">
        {loading ? (
          <LoadingState message="Loading audit trail..." />
        ) : data ? (
          <Card padding="none">
            <div className="border-b border-border-subtle px-6 py-4">
              <div className="flex items-center gap-2">
                <ScrollText className="h-5 w-5 text-gov-blue" />
                <h3 className="text-base font-semibold text-navy-800">
                  Activity Trail
                </h3>
                <Badge variant="neutral">{data.length} entries</Badge>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-border-subtle bg-navy-50/50">
                    <th className="px-6 py-3 text-left text-xs font-semibold text-navy-500 uppercase tracking-wide">
                      Status
                    </th>
                    <th className="px-4 py-3 text-left text-xs font-semibold text-navy-500 uppercase tracking-wide">
                      Timestamp
                    </th>
                    <th className="px-4 py-3 text-left text-xs font-semibold text-navy-500 uppercase tracking-wide">
                      Action
                    </th>
                    <th className="px-4 py-3 text-left text-xs font-semibold text-navy-500 uppercase tracking-wide">
                      Stage
                    </th>
                    <th className="px-4 py-3 text-left text-xs font-semibold text-navy-500 uppercase tracking-wide">
                      User
                    </th>
                    <th className="px-6 py-3 text-left text-xs font-semibold text-navy-500 uppercase tracking-wide">
                      Details
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border-subtle">
                  {data.map((entry) => (
                    <tr
                      key={entry.id}
                      className="transition-colors hover:bg-navy-50/30"
                    >
                      <td className="px-6 py-3">
                        <div className="flex items-center gap-1.5">
                          {statusIcons[entry.status]}
                        </div>
                      </td>
                      <td className="whitespace-nowrap px-4 py-3 text-xs text-navy-500">
                        {formatTime(entry.timestamp)}
                      </td>
                      <td className="px-4 py-3 font-medium text-navy-800">
                        {entry.action}
                      </td>
                      <td className="px-4 py-3">
                        <Badge
                          variant={
                            entry.stage === "report"
                              ? "success"
                              : entry.stage === "validate"
                              ? "warning"
                              : "info"
                          }
                          size="sm"
                        >
                          {stageLabels[entry.stage]}
                        </Badge>
                      </td>
                      <td className="whitespace-nowrap px-4 py-3 text-navy-600">
                        {entry.user}
                      </td>
                      <td className="px-6 py-3 text-navy-500 max-w-sm truncate">
                        {entry.details}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        ) : null}
      </div>
    </div>
  );
}
