import { Link } from "react-router-dom";
import {
  Upload,
  ShieldCheck,
  FileText,
  ClipboardCheck,
  FileOutput,
  ArrowRight,
  ChevronRight,
} from "lucide-react";
import Button from "@/components/ui/Button";

function PipelineDiagram() {
  const steps = [
    { icon: Upload, label: "Upload", color: "text-blue-600 bg-blue-50 border-blue-200" },
    { icon: ShieldCheck, label: "Anonymize", color: "text-emerald-600 bg-emerald-50 border-emerald-200" },
    { icon: FileText, label: "Summarize", color: "text-violet-600 bg-violet-50 border-violet-200" },
    { icon: ClipboardCheck, label: "Validate", color: "text-amber-600 bg-amber-50 border-amber-200" },
    { icon: FileOutput, label: "Report", color: "text-gov-blue bg-blue-50 border-navy-200" },
  ];

  return (
    <div className="relative">
      {/* Background card */}
      <div className="rounded-2xl border border-border-subtle bg-white p-8 shadow-lg">
        <p className="mb-6 text-center text-xs font-semibold text-navy-400 uppercase tracking-widest">
          Automated Pipeline
        </p>

        <div className="flex flex-col items-center gap-3">
          {steps.map((step, idx) => (
            <div key={step.label} className="flex w-full items-center gap-3">
              <div
                className={`flex h-12 w-12 shrink-0 items-center justify-center rounded-xl border ${step.color}`}
              >
                <step.icon className="h-5 w-5" />
              </div>
              <div className="flex-1">
                <p className="text-sm font-semibold text-navy-800">
                  {step.label}
                </p>
                <div className="mt-1 h-1.5 rounded-full bg-navy-100">
                  <div
                    className="h-1.5 rounded-full bg-gov-blue/70 transition-all duration-1000"
                    style={{ width: `${100 - idx * 8}%` }}
                  />
                </div>
              </div>
              <span className="text-xs font-semibold text-emerald-600">
                {100 - idx * 8}%
              </span>
            </div>
          ))}
        </div>

        {/* Stats row */}
        <div className="mt-6 grid grid-cols-3 gap-3 border-t border-border-subtle pt-5">
          <div className="text-center">
            <p className="text-lg font-bold text-navy-900">4.2s</p>
            <p className="text-[10px] text-navy-500">Avg. Processing</p>
          </div>
          <div className="text-center">
            <p className="text-lg font-bold text-navy-900">91%</p>
            <p className="text-[10px] text-navy-500">AI Confidence</p>
          </div>
          <div className="text-center">
            <p className="text-lg font-bold text-navy-900">99.8%</p>
            <p className="text-[10px] text-navy-500">Uptime</p>
          </div>
        </div>
      </div>

      {/* Decorative dots */}
      <div className="absolute -right-3 -top-3 h-6 w-6 rounded-full border-2 border-navy-200 bg-white" />
      <div className="absolute -bottom-3 -left-3 h-4 w-4 rounded-full bg-gov-blue/20" />
    </div>
  );
}

export default function HeroSection() {
  return (
    <section className="relative overflow-hidden bg-gradient-to-b from-white to-navy-50/50 py-20 lg:py-28">
      {/* Subtle grid background */}
      <div
        className="pointer-events-none absolute inset-0 opacity-[0.03]"
        style={{
          backgroundImage:
            "linear-gradient(#1a3a5c 1px, transparent 1px), linear-gradient(90deg, #1a3a5c 1px, transparent 1px)",
          backgroundSize: "40px 40px",
        }}
      />

      <div className="relative mx-auto max-w-7xl px-6">
        <div className="grid items-center gap-12 lg:grid-cols-2 lg:gap-16">
          {/* Left — Copy */}
          <div>
            <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-navy-200 bg-white px-3 py-1.5 text-xs font-medium text-navy-600 shadow-sm">
              <span className="inline-block h-1.5 w-1.5 rounded-full bg-emerald-500" />
              Built for CDSCO &amp; Indian Regulatory Bodies
            </div>

            <h1 className="text-4xl font-bold leading-tight tracking-tight text-navy-900 lg:text-5xl">
              AI-Powered Regulatory{" "}
              <span className="text-gov-blue">Intelligence</span> for Faster
              Healthcare Approvals
            </h1>

            <p className="mt-5 max-w-lg text-base leading-relaxed text-navy-600">
              Automate CDSCO document workflows — from upload to final report.
              VaidyaNetra uses advanced NLP models to anonymize, summarize,
              validate, and compare regulatory submissions with confidence
              scoring at every step.
            </p>

            <div className="mt-8 flex flex-wrap items-center gap-4">
              <Link to="/">
                <Button size="lg">
                  Get Started
                  <ArrowRight className="h-4 w-4" />
                </Button>
              </Link>
              <a href="#workflow">
                <Button variant="outline" size="lg">
                  View Demo
                  <ChevronRight className="h-4 w-4" />
                </Button>
              </a>
            </div>

            <div className="mt-10 flex items-center gap-6 border-t border-border-subtle pt-6">
              <div>
                <p className="text-2xl font-bold text-navy-900">47+</p>
                <p className="text-xs text-navy-500">Documents Processed</p>
              </div>
              <div className="h-10 w-px bg-border-subtle" />
              <div>
                <p className="text-2xl font-bold text-navy-900">6</p>
                <p className="text-xs text-navy-500">AI Models Active</p>
              </div>
              <div className="h-10 w-px bg-border-subtle" />
              <div>
                <p className="text-2xl font-bold text-navy-900">73%</p>
                <p className="text-xs text-navy-500">Faster Review Cycle</p>
              </div>
            </div>
          </div>

          {/* Right — Pipeline diagram */}
          <div className="flex justify-center lg:justify-end">
            <div className="w-full max-w-sm">
              <PipelineDiagram />
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
