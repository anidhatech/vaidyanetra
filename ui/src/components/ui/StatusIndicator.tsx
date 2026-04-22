import type { StageStatus } from "@/types";

interface StatusIndicatorProps {
  status: StageStatus;
  label?: string;
  size?: "sm" | "md";
}

const statusConfig: Record<
  StageStatus,
  { dot: string; text: string; label: string }
> = {
  pending: { dot: "bg-gray-400", text: "text-gray-600", label: "Pending" },
  processing: {
    dot: "bg-amber-400 animate-pulse",
    text: "text-amber-700",
    label: "Processing",
  },
  completed: { dot: "bg-emerald-500", text: "text-emerald-700", label: "Completed" },
  error: { dot: "bg-red-500", text: "text-red-700", label: "Error" },
};

export default function StatusIndicator({
  status,
  label,
  size = "sm",
}: StatusIndicatorProps) {
  const config = statusConfig[status];
  const dotSize = size === "sm" ? "h-2 w-2" : "h-2.5 w-2.5";
  const textSize = size === "sm" ? "text-xs" : "text-sm";

  return (
    <span className="inline-flex items-center gap-1.5">
      <span className={`inline-block rounded-full ${dotSize} ${config.dot}`} />
      <span className={`font-medium ${textSize} ${config.text}`}>
        {label ?? config.label}
      </span>
    </span>
  );
}
