interface ConfidenceScoreProps {
  score: number;
  label?: string;
  size?: "sm" | "md" | "lg";
}

function getScoreColor(score: number): string {
  if (score >= 0.85) return "text-emerald-600";
  if (score >= 0.7) return "text-amber-600";
  return "text-red-600";
}

function getTrackColor(score: number): string {
  if (score >= 0.85) return "stroke-emerald-500";
  if (score >= 0.7) return "stroke-amber-500";
  return "stroke-red-500";
}

const sizeMap = {
  sm: { svgSize: 48, strokeWidth: 3, textSize: "text-xs", labelSize: "text-[9px]" },
  md: { svgSize: 64, strokeWidth: 4, textSize: "text-sm", labelSize: "text-[10px]" },
  lg: { svgSize: 80, strokeWidth: 5, textSize: "text-base", labelSize: "text-xs" },
};

export default function ConfidenceScore({
  score,
  label = "Confidence",
  size = "md",
}: ConfidenceScoreProps) {
  const { svgSize, strokeWidth, textSize, labelSize } = sizeMap[size];
  const radius = (svgSize - strokeWidth * 2) / 2;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference * (1 - score);

  return (
    <div className="inline-flex flex-col items-center gap-1">
      <div className="relative" style={{ width: svgSize, height: svgSize }}>
        <svg
          width={svgSize}
          height={svgSize}
          className="-rotate-90"
          viewBox={`0 0 ${svgSize} ${svgSize}`}
        >
          <circle
            cx={svgSize / 2}
            cy={svgSize / 2}
            r={radius}
            fill="none"
            className="stroke-navy-100"
            strokeWidth={strokeWidth}
          />
          <circle
            cx={svgSize / 2}
            cy={svgSize / 2}
            r={radius}
            fill="none"
            className={`transition-all duration-700 ease-out ${getTrackColor(score)}`}
            strokeWidth={strokeWidth}
            strokeDasharray={circumference}
            strokeDashoffset={offset}
            strokeLinecap="round"
          />
        </svg>
        <span
          className={`absolute inset-0 flex items-center justify-center font-semibold ${textSize} ${getScoreColor(score)}`}
        >
          {Math.round(score * 100)}%
        </span>
      </div>
      {label && (
        <span className={`font-medium text-navy-500 ${labelSize}`}>
          {label}
        </span>
      )}
    </div>
  );
}
