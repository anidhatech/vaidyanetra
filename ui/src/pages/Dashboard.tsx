import { useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  FileText,
  ShieldCheck,
  ClipboardCheck,
  GitCompareArrows,
  FileOutput,
  AlertTriangle,
  CheckCircle2,
  Clock,
  TrendingUp,
} from "lucide-react";
import Header from "@/components/layout/Header";
import Card, { CardHeader } from "@/components/ui/Card";
import WorkflowTracker from "@/components/ui/WorkflowTracker";
import StatusIndicator from "@/components/ui/StatusIndicator";
import ConfidenceScore from "@/components/ui/ConfidenceScore";
import Badge from "@/components/ui/Badge";
import IntegrationEcosystem from "@/components/common/IntegrationEcosystem";
import type { WorkflowStage, StageStatus } from "@/types";

const INITIAL_STAGES: Record<WorkflowStage, StageStatus> = {
  upload: "completed",
  anonymize: "completed",
  summarize: "completed",
  validate: "completed",
  compare: "completed",
  report: "completed",
};

const STATS = [
  {
    label: "Documents Processed",
    value: "47",
    change: "+12 this week",
    icon: FileText,
    color: "bg-blue-50 text-gov-blue",
  },
  {
    label: "Compliance Rate",
    value: "73.2%",
    change: "+4.1% vs last month",
    icon: CheckCircle2,
    color: "bg-emerald-50 text-emerald-600",
  },
  {
    label: "Critical Findings",
    value: "8",
    change: "3 pending action",
    icon: AlertTriangle,
    color: "bg-red-50 text-red-600",
  },
  {
    label: "Avg. Processing Time",
    value: "4.2s",
    change: "-0.8s improvement",
    icon: Clock,
    color: "bg-amber-50 text-amber-600",
  },
];

const RECENT_DOCS = [
  { name: "inspection_varanasi_jan2024.pdf", status: "completed" as StageStatus, score: 58.5, date: "22 Jan 2024" },
  { name: "adr_report_aiims_delhi.pdf", status: "completed" as StageStatus, score: 82.1, date: "20 Jan 2024" },
  { name: "district_hospital_lucknow.pdf", status: "processing" as StageStatus, score: null, date: "19 Jan 2024" },
  { name: "pharma_audit_mumbai_q4.pdf", status: "completed" as StageStatus, score: 91.3, date: "18 Jan 2024" },
  { name: "blood_bank_inspection_pune.pdf", status: "pending" as StageStatus, score: null, date: "17 Jan 2024" },
];

export default function Dashboard() {
  const navigate = useNavigate();
  const [stages] = useState(INITIAL_STAGES);
  const [currentStage, setCurrentStage] = useState<WorkflowStage>("report");

  const handleStageClick = (stage: WorkflowStage) => {
    setCurrentStage(stage);
    const routes: Record<WorkflowStage, string> = {
      upload: "/upload",
      anonymize: "/anonymize",
      summarize: "/summarize",
      validate: "/validate",
      compare: "/compare",
      report: "/report",
    };
    navigate(routes[stage]);
  };

  return (
    <div>
      <Header
        title="Dashboard"
        subtitle="VaidyaNetra Regulatory Intelligence Platform"
      />

      <div className="space-y-6 p-6">
        {/* Workflow tracker */}
        <WorkflowTracker
          stages={stages}
          currentStage={currentStage}
          onStageClick={handleStageClick}
        />

        {/* Stats */}
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {STATS.map((stat) => (
            <Card key={stat.label}>
              <div className="flex items-start justify-between">
                <div>
                  <p className="text-xs font-medium text-navy-500 uppercase tracking-wide">
                    {stat.label}
                  </p>
                  <p className="mt-1 text-2xl font-bold text-navy-900">
                    {stat.value}
                  </p>
                  <p className="mt-1 flex items-center gap-1 text-xs text-navy-500">
                    <TrendingUp className="h-3 w-3" />
                    {stat.change}
                  </p>
                </div>
                <div className={`rounded-lg p-2.5 ${stat.color}`}>
                  <stat.icon className="h-5 w-5" />
                </div>
              </div>
            </Card>
          ))}
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
          {/* Recent documents */}
          <Card className="lg:col-span-2">
            <CardHeader
              title="Recent Documents"
              subtitle="Latest regulatory documents processed"
            />
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-border-subtle">
                    <th className="pb-3 pr-4 text-left text-xs font-semibold text-navy-500 uppercase tracking-wide">
                      Document
                    </th>
                    <th className="pb-3 pr-4 text-left text-xs font-semibold text-navy-500 uppercase tracking-wide">
                      Status
                    </th>
                    <th className="pb-3 pr-4 text-left text-xs font-semibold text-navy-500 uppercase tracking-wide">
                      Compliance
                    </th>
                    <th className="pb-3 text-left text-xs font-semibold text-navy-500 uppercase tracking-wide">
                      Date
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border-subtle">
                  {RECENT_DOCS.map((doc) => (
                    <tr
                      key={doc.name}
                      className="cursor-pointer transition-colors hover:bg-navy-50/50"
                    >
                      <td className="py-3 pr-4">
                        <div className="flex items-center gap-2">
                          <FileText className="h-4 w-4 text-navy-400" />
                          <span className="font-medium text-navy-800 truncate max-w-[250px]">
                            {doc.name}
                          </span>
                        </div>
                      </td>
                      <td className="py-3 pr-4">
                        <StatusIndicator status={doc.status} />
                      </td>
                      <td className="py-3 pr-4">
                        {doc.score !== null ? (
                          <Badge
                            variant={
                              doc.score >= 75
                                ? "success"
                                : doc.score >= 50
                                ? "warning"
                                : "critical"
                            }
                          >
                            {doc.score}%
                          </Badge>
                        ) : (
                          <span className="text-xs text-navy-400">—</span>
                        )}
                      </td>
                      <td className="py-3 text-navy-500">{doc.date}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          {/* System performance */}
          <Card>
            <CardHeader title="System Performance" subtitle="Model confidence scores" />
            <div className="flex flex-wrap justify-center gap-6 py-4">
              <ConfidenceScore score={0.91} label="Summarizer" size="md" />
              <ConfidenceScore score={0.62} label="Validator" size="md" />
              <ConfidenceScore score={0.88} label="Comparator" size="md" />
              <ConfidenceScore score={0.91} label="Report Gen" size="md" />
            </div>
            <div className="mt-4 space-y-2 border-t border-border-subtle pt-4">
              <div className="flex justify-between text-xs">
                <span className="text-navy-500">Anonymizer Uptime</span>
                <span className="font-medium text-emerald-600">99.8%</span>
              </div>
              <div className="flex justify-between text-xs">
                <span className="text-navy-500">Avg Latency</span>
                <span className="font-medium text-navy-700">1.2s</span>
              </div>
              <div className="flex justify-between text-xs">
                <span className="text-navy-500">Models Loaded</span>
                <span className="font-medium text-navy-700">6 / 6</span>
              </div>
            </div>
          </Card>
        </div>
        {/* Integration ecosystem */}
        <IntegrationEcosystem />
      </div>
    </div>
  );
}
