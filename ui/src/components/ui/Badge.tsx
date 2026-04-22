interface BadgeProps {
  variant: "critical" | "warning" | "info" | "success" | "neutral";
  children: React.ReactNode;
  size?: "sm" | "md";
}

const variantStyles: Record<BadgeProps["variant"], string> = {
  critical: "bg-red-50 text-red-700 ring-red-600/20",
  warning: "bg-amber-50 text-amber-700 ring-amber-600/20",
  info: "bg-blue-50 text-blue-700 ring-blue-600/20",
  success: "bg-emerald-50 text-emerald-700 ring-emerald-600/20",
  neutral: "bg-gray-50 text-gray-600 ring-gray-500/20",
};

export default function Badge({ variant, children, size = "sm" }: BadgeProps) {
  const sizeClass = size === "sm" ? "px-2 py-0.5 text-xs" : "px-2.5 py-1 text-sm";
  return (
    <span
      className={`inline-flex items-center rounded-md font-medium ring-1 ring-inset ${sizeClass} ${variantStyles[variant]}`}
    >
      {children}
    </span>
  );
}
