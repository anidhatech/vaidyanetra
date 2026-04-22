interface ProgressBarProps {
  value: number;
  max?: number;
  size?: "sm" | "md";
  color?: "blue" | "green" | "amber" | "red";
  showLabel?: boolean;
}

const colors = {
  blue: "bg-gov-blue",
  green: "bg-gov-green",
  amber: "bg-gov-amber",
  red: "bg-gov-red",
};

export default function ProgressBar({
  value,
  max = 100,
  size = "md",
  color = "blue",
  showLabel = false,
}: ProgressBarProps) {
  const pct = Math.min(100, Math.max(0, (value / max) * 100));
  const height = size === "sm" ? "h-1.5" : "h-2.5";

  return (
    <div className="w-full">
      {showLabel && (
        <div className="mb-1 flex justify-between text-xs text-navy-500">
          <span>Progress</span>
          <span>{Math.round(pct)}%</span>
        </div>
      )}
      <div className={`w-full rounded-full bg-navy-100 ${height}`}>
        <div
          className={`rounded-full transition-all duration-500 ease-out ${height} ${colors[color]}`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}
