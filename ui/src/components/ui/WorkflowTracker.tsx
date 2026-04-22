import {
  Upload,
  ShieldCheck,
  FileText,
  ClipboardCheck,
  GitCompareArrows,
  FileOutput,
  Check,
  Loader2,
} from "lucide-react";
import type { WorkflowStage, StageStatus } from "@/types";

interface WorkflowTrackerProps {
  stages: Record<WorkflowStage, StageStatus>;
  currentStage: WorkflowStage;
  onStageClick: (stage: WorkflowStage) => void;
}

const STAGES: { key: WorkflowStage; label: string; icon: typeof Upload }[] = [
  { key: "upload", label: "Upload", icon: Upload },
  { key: "anonymize", label: "Anonymize", icon: ShieldCheck },
  { key: "summarize", label: "Summarize", icon: FileText },
  { key: "validate", label: "Validate", icon: ClipboardCheck },
  { key: "compare", label: "Compare", icon: GitCompareArrows },
  { key: "report", label: "Report", icon: FileOutput },
];

function StageIcon({
  status,
  Icon,
}: {
  status: StageStatus;
  Icon: typeof Upload;
}) {
  if (status === "completed") return <Check className="h-4 w-4" />;
  if (status === "processing")
    return <Loader2 className="h-4 w-4 animate-spin" />;
  return <Icon className="h-4 w-4" />;
}

export default function WorkflowTracker({
  stages,
  currentStage,
  onStageClick,
}: WorkflowTrackerProps) {
  return (
    <nav className="flex items-center gap-1 rounded-xl border border-border-subtle bg-surface-raised p-2 shadow-sm">
      {STAGES.map((stage, idx) => {
        const status = stages[stage.key];
        const isCurrent = stage.key === currentStage;

        let containerStyle =
          "flex items-center gap-2 rounded-lg px-3 py-2 text-sm font-medium transition-colors cursor-pointer select-none ";

        if (isCurrent) {
          containerStyle += "bg-gov-blue text-white";
        } else if (status === "completed") {
          containerStyle +=
            "bg-emerald-50 text-emerald-700 hover:bg-emerald-100";
        } else if (status === "processing") {
          containerStyle += "bg-amber-50 text-amber-700";
        } else {
          containerStyle += "text-navy-400 hover:text-navy-600 hover:bg-navy-50";
        }

        return (
          <div key={stage.key} className="flex items-center">
            <button
              className={containerStyle}
              onClick={() => onStageClick(stage.key)}
            >
              <StageIcon status={status} Icon={stage.icon} />
              <span className="hidden lg:inline">{stage.label}</span>
            </button>
            {idx < STAGES.length - 1 && (
              <div
                className={`mx-1 h-px w-4 ${
                  status === "completed" ? "bg-emerald-300" : "bg-navy-200"
                }`}
              />
            )}
          </div>
        );
      })}
    </nav>
  );
}
