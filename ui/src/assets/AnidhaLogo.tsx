interface AnidhaLogoProps {
  size?: number;
  className?: string;
}

export default function AnidhaLogo({ size = 32, className = "" }: AnidhaLogoProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 120 120"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
    >
      {/* Hexagon outline */}
      <path
        d="M60 8L108 32V80L60 112L12 80V32L60 8Z"
        fill="#dbe9f5"
        stroke="#1a3a5c"
        strokeWidth="5"
        strokeLinejoin="round"
      />
      {/* Letter A */}
      <path
        d="M60 28L82 82H72L67 70H53L48 82H38L60 28Z"
        fill="#ffffff"
        opacity="0.85"
      />
      <path d="M56 62H64L60 50L56 62Z" fill="#dbe9f5" />
      {/* Crossbar accent */}
      <rect x="48" y="66" width="24" height="5" rx="2.5" fill="#1a3a5c" />
      {/* Connection nodes */}
      <circle cx="60" cy="22" r="4" fill="#1a3a5c" />
      <circle cx="60" cy="98" r="4" fill="#1a3a5c" />
      <circle cx="26" cy="56" r="4" fill="#1a3a5c" />
      <circle cx="94" cy="56" r="4" fill="#1a3a5c" />
      {/* Dashed connection lines */}
      <line x1="12" y1="56" x2="22" y2="56" stroke="#1a3a5c" strokeWidth="2" strokeDasharray="4 3" />
      <line x1="98" y1="56" x2="108" y2="56" stroke="#1a3a5c" strokeWidth="2" strokeDasharray="4 3" />
      <line x1="60" y1="102" x2="60" y2="108" stroke="#1a3a5c" strokeWidth="2" strokeDasharray="4 3" />
    </svg>
  );
}
