interface LogoCardProps {
  name: string;
  category: string;
  icon: React.ReactNode;
}

function LogoCard({ name, category, icon }: LogoCardProps) {
  return (
    <div className="group flex flex-col items-center gap-2 rounded-xl border border-border-subtle bg-white p-5 shadow-sm transition-all hover:border-navy-300 hover:shadow-md">
      <div className="flex h-12 w-12 items-center justify-center grayscale transition-all group-hover:grayscale-0">
        {icon}
      </div>
      <p className="text-xs font-semibold text-navy-700">{name}</p>
      <p className="text-[10px] text-navy-400">{category}</p>
    </div>
  );
}

/* Placeholder SVG icons for each integration */

function CDSCOIcon() {
  return (
    <svg viewBox="0 0 48 48" className="h-10 w-10" fill="none">
      <rect width="48" height="48" rx="8" fill="#1a3a5c" fillOpacity="0.1" />
      <path d="M14 16h20v2H14zM14 22h20v2H14zM14 28h14v2H14z" fill="#1a3a5c" />
      <circle cx="36" cy="34" r="6" fill="#1a3a5c" fillOpacity="0.2" stroke="#1a3a5c" strokeWidth="1.5" />
      <path d="M34 34l1.5 1.5L38 32" stroke="#1a3a5c" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function SUGAMIcon() {
  return (
    <svg viewBox="0 0 48 48" className="h-10 w-10" fill="none">
      <rect width="48" height="48" rx="8" fill="#15803d" fillOpacity="0.1" />
      <path d="M24 10L38 18V34L24 42L10 34V18L24 10Z" stroke="#15803d" strokeWidth="1.5" fill="none" />
      <path d="M24 18v12M18 24h12" stroke="#15803d" strokeWidth="2" strokeLinecap="round" />
    </svg>
  );
}

function PvPIIcon() {
  return (
    <svg viewBox="0 0 48 48" className="h-10 w-10" fill="none">
      <rect width="48" height="48" rx="8" fill="#7c3aed" fillOpacity="0.1" />
      <path d="M16 14h16a2 2 0 012 2v16a2 2 0 01-2 2H16a2 2 0 01-2-2V16a2 2 0 012-2z" stroke="#7c3aed" strokeWidth="1.5" />
      <path d="M19 20h10M19 24h7M19 28h4" stroke="#7c3aed" strokeWidth="1.5" strokeLinecap="round" />
      <circle cx="34" cy="14" r="5" fill="#7c3aed" fillOpacity="0.2" stroke="#7c3aed" strokeWidth="1.5" />
      <path d="M32.5 14l1 1 2-2" stroke="#7c3aed" strokeWidth="1.2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function HL7Icon() {
  return (
    <svg viewBox="0 0 48 48" className="h-10 w-10" fill="none">
      <rect width="48" height="48" rx="8" fill="#dc2626" fillOpacity="0.1" />
      <path d="M14 16v16M14 24h8M22 16v16" stroke="#dc2626" strokeWidth="2.5" strokeLinecap="round" />
      <path d="M28 32V16l6 16V16" stroke="#dc2626" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function DigiLockerIcon() {
  return (
    <svg viewBox="0 0 48 48" className="h-10 w-10" fill="none">
      <rect width="48" height="48" rx="8" fill="#0369a1" fillOpacity="0.1" />
      <rect x="14" y="22" width="20" height="14" rx="2" stroke="#0369a1" strokeWidth="1.5" />
      <path d="M19 22v-4a5 5 0 0110 0v4" stroke="#0369a1" strokeWidth="1.5" strokeLinecap="round" />
      <circle cx="24" cy="29" r="2" fill="#0369a1" />
      <path d="M24 31v2" stroke="#0369a1" strokeWidth="1.5" strokeLinecap="round" />
    </svg>
  );
}

function AWSIcon() {
  return (
    <svg viewBox="0 0 48 48" className="h-10 w-10" fill="none">
      <rect width="48" height="48" rx="8" fill="#f59e0b" fillOpacity="0.1" />
      <path d="M16 28l4-12h2l4 12" stroke="#d97706" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M17.5 25h7" stroke="#d97706" strokeWidth="1.5" strokeLinecap="round" />
      <path d="M28 16l3 8 3-8M28 28l3-4 3 4" stroke="#d97706" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M10 32c6 4 22 4 28 0" stroke="#d97706" strokeWidth="1.5" strokeLinecap="round" />
    </svg>
  );
}

function AzureIcon() {
  return (
    <svg viewBox="0 0 48 48" className="h-10 w-10" fill="none">
      <rect width="48" height="48" rx="8" fill="#0284c7" fillOpacity="0.1" />
      <path d="M18 36L28 12h-8l-6 14h8l-10 10h16" stroke="#0284c7" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M26 24l8 12H22" stroke="#0284c7" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function GCPIcon() {
  return (
    <svg viewBox="0 0 48 48" className="h-10 w-10" fill="none">
      <rect width="48" height="48" rx="8" fill="#dc2626" fillOpacity="0.08" />
      <path d="M24 14l-10 6v12l10 6 10-6V20l-10-6z" stroke="#4285f4" strokeWidth="1.5" fill="none" />
      <path d="M24 14v12l10-6" stroke="#ea4335" strokeWidth="1.5" />
      <path d="M24 26v12l10-6" stroke="#34a853" strokeWidth="1.5" />
      <path d="M14 20l10 6" stroke="#fbbc04" strokeWidth="1.5" />
    </svg>
  );
}

function DockerIcon() {
  return (
    <svg viewBox="0 0 48 48" className="h-10 w-10" fill="none">
      <rect width="48" height="48" rx="8" fill="#0ea5e9" fillOpacity="0.1" />
      <path d="M6 24c1-6 6-8 8-8h2v3h4v-3h3v-4h3v4h4v3h2c2 0 5 2 6 5-2-1-4-1-5 0-2 1-3 4-2 7s4 6 8 6c-2 4-6 6-10 6H17c-6 0-10-4-11-10z" stroke="#0ea5e9" strokeWidth="1.5" fill="none" />
      <rect x="16" y="20" width="3" height="3" rx="0.5" fill="#0ea5e9" />
      <rect x="20.5" y="20" width="3" height="3" rx="0.5" fill="#0ea5e9" />
      <rect x="25" y="20" width="3" height="3" rx="0.5" fill="#0ea5e9" />
      <rect x="20.5" y="16" width="3" height="3" rx="0.5" fill="#0ea5e9" />
      <rect x="25" y="16" width="3" height="3" rx="0.5" fill="#0ea5e9" />
    </svg>
  );
}

const INTEGRATIONS: LogoCardProps[] = [
  { name: "CDSCO", category: "Regulatory", icon: <CDSCOIcon /> },
  { name: "SUGAM Portal", category: "Regulatory", icon: <SUGAMIcon /> },
  { name: "PvPI", category: "Pharmacovigilance", icon: <PvPIIcon /> },
  { name: "HL7 / FHIR", category: "Healthcare", icon: <HL7Icon /> },
  { name: "DigiLocker", category: "Government", icon: <DigiLockerIcon /> },
  { name: "AWS", category: "Cloud", icon: <AWSIcon /> },
  { name: "Microsoft Azure", category: "Cloud", icon: <AzureIcon /> },
  { name: "Google Cloud", category: "Cloud", icon: <GCPIcon /> },
  { name: "Docker / K8s", category: "Infrastructure", icon: <DockerIcon /> },
];

interface IntegrationEcosystemProps {
  showHeader?: boolean;
}

export default function IntegrationEcosystem({
  showHeader = true,
}: IntegrationEcosystemProps) {
  return (
    <section>
      {showHeader && (
        <div className="mb-5">
          <h3 className="text-base font-semibold text-navy-800">
            Designed for Integration with Regulatory &amp; Healthcare Ecosystems
          </h3>
          <p className="mt-1 text-xs text-navy-500">
            Compatible with Indian regulatory portals, global healthcare
            standards, and enterprise cloud infrastructure
          </p>
        </div>
      )}
      <div className="grid grid-cols-3 gap-3 sm:grid-cols-5 lg:grid-cols-9">
        {INTEGRATIONS.map((integration) => (
          <LogoCard key={integration.name} {...integration} />
        ))}
      </div>
    </section>
  );
}
