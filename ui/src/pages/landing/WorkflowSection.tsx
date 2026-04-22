import {
  Upload,
  ShieldCheck,
  FileText,
  ClipboardCheck,
  FileOutput,
  ArrowRight,
} from "lucide-react";

const STEPS = [
  {
    icon: Upload,
    title: "Upload",
    description:
      "Drag & drop regulatory documents (PDF, DOCX) with automatic format detection and queuing.",
    color: "bg-blue-50 text-blue-700 border-blue-200",
  },
  {
    icon: ShieldCheck,
    title: "Anonymize",
    description:
      "NER-powered detection and masking of PII — names, Aadhaar, phone numbers, and medical identifiers.",
    color: "bg-emerald-50 text-emerald-700 border-emerald-200",
  },
  {
    icon: FileText,
    title: "Summarize",
    description:
      "BigBird-PEGASUS extracts key findings, risk indicators, and recommendations with confidence scoring.",
    color: "bg-violet-50 text-violet-700 border-violet-200",
  },
  {
    icon: ClipboardCheck,
    title: "Validate",
    description:
      "Schema-based completeness checks, DeBERTa SAE classification, duplicate detection, and XGBoost scoring.",
    color: "bg-amber-50 text-amber-700 border-amber-200",
  },
  {
    icon: FileOutput,
    title: "Report",
    description:
      "Structured reports with observations, non-compliance findings, and PDF export.",
    color: "bg-navy-50 text-gov-blue border-navy-200",
  },
];

export default function WorkflowSection() {
  return (
    <section id="workflow" className="bg-white py-20">
      <div className="mx-auto max-w-7xl px-6">
        <div className="mb-12 text-center">
          <p className="text-xs font-semibold text-gov-blue uppercase tracking-widest">
            How It Works
          </p>
          <h2 className="mt-2 text-3xl font-bold text-navy-900">
            End-to-End Regulatory Workflow Automation
          </h2>
          <p className="mx-auto mt-3 max-w-2xl text-sm text-navy-500">
            Five automated stages transform raw regulatory documents into
            structured, validated reports — reducing review cycles by up to 73%.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
          {STEPS.map((step, idx) => (
            <div key={step.title} className="flex items-stretch gap-2">
              <div
                className={`flex flex-1 flex-col rounded-xl border p-5 transition-shadow hover:shadow-md ${step.color.split(" ")[0]} border-${step.color.split("border-")[1]}`}
              >
                {/* Step number */}
                <div className="mb-3 flex items-center justify-between">
                  <div
                    className={`flex h-10 w-10 items-center justify-center rounded-lg border ${step.color}`}
                  >
                    <step.icon className="h-5 w-5" />
                  </div>
                  <span className="text-xs font-bold text-navy-300">
                    {String(idx + 1).padStart(2, "0")}
                  </span>
                </div>
                <h3 className="text-sm font-bold text-navy-900">
                  {step.title}
                </h3>
                <p className="mt-2 flex-1 text-xs leading-relaxed text-navy-600">
                  {step.description}
                </p>
              </div>
              {idx < STEPS.length - 1 && (
                <div className="hidden items-center lg:flex">
                  <ArrowRight className="h-4 w-4 text-navy-300" />
                </div>
              )}
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
