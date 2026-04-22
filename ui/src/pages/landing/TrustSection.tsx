import {
  ShieldCheck,
  Lock,
  ScrollText,
  Cloud,
} from "lucide-react";

const BADGES = [
  {
    icon: ShieldCheck,
    title: "DPDP Act 2023 Compliant",
    description:
      "Built with India's Digital Personal Data Protection Act requirements embedded in every pipeline stage.",
  },
  {
    icon: Lock,
    title: "Secure Data Processing",
    description:
      "End-to-end encryption, JWT-based authentication, and role-based access control for regulatory data.",
  },
  {
    icon: ScrollText,
    title: "Audit Logging Enabled",
    description:
      "Complete activity trail for every document — from upload through processing to final report generation.",
  },
  {
    icon: Cloud,
    title: "Scalable Cloud Architecture",
    description:
      "Microservice architecture with containerized deployment, auto-scaling, and multi-region support.",
  },
];

export default function TrustSection() {
  return (
    <section className="bg-surface py-20">
      <div className="mx-auto max-w-7xl px-6">
        <div className="mb-12 text-center">
          <p className="text-xs font-semibold text-gov-blue uppercase tracking-widest">
            Trust &amp; Compliance
          </p>
          <h2 className="mt-2 text-3xl font-bold text-navy-900">
            Enterprise-Grade Security &amp; Compliance
          </h2>
          <p className="mx-auto mt-3 max-w-2xl text-sm text-navy-500">
            Designed for government and healthcare environments with strict
            data protection, auditability, and security requirements.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {BADGES.map((badge) => (
            <div
              key={badge.title}
              className="flex flex-col items-center rounded-xl border border-border-subtle bg-white p-6 text-center shadow-sm"
            >
              <div className="flex h-14 w-14 items-center justify-center rounded-full bg-gov-blue/10 text-gov-blue">
                <badge.icon className="h-7 w-7" />
              </div>
              <h3 className="mt-4 text-sm font-bold text-navy-900">
                {badge.title}
              </h3>
              <p className="mt-2 text-xs leading-relaxed text-navy-500">
                {badge.description}
              </p>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
