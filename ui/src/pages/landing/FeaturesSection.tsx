import {
  ShieldCheck,
  FileText,
  ClipboardCheck,
  GitCompareArrows,
  FileOutput,
  Brain,
} from "lucide-react";

interface FeatureCardProps {
  icon: React.ReactNode;
  title: string;
  description: string;
}

function FeatureCard({ icon, title, description }: FeatureCardProps) {
  return (
    <div className="group rounded-xl border border-border-subtle bg-white p-6 shadow-sm transition-all hover:border-navy-300 hover:shadow-md">
      <div className="mb-4 inline-flex rounded-xl bg-navy-50 p-3 text-gov-blue transition-colors group-hover:bg-gov-blue group-hover:text-white">
        {icon}
      </div>
      <h3 className="text-base font-semibold text-navy-900">{title}</h3>
      <p className="mt-2 text-sm leading-relaxed text-navy-500">
        {description}
      </p>
    </div>
  );
}

const FEATURES: FeatureCardProps[] = [
  {
    icon: <ShieldCheck className="h-6 w-6" />,
    title: "Data Anonymization",
    description:
      "Automatically detect and mask 14+ PII categories including Aadhaar, patient names, phone numbers, and medical registration IDs using fine-tuned NER models.",
  },
  {
    icon: <FileText className="h-6 w-6" />,
    title: "Document Summarization",
    description:
      "Long-context summarization with BigBird-PEGASUS handles 10K+ token documents. Optional LLaMA 3 refinement with NLI-based factual consistency verification.",
  },
  {
    icon: <ClipboardCheck className="h-6 w-6" />,
    title: "Completeness Validation",
    description:
      "Rule-based schema checking, DeBERTa SAE severity classification, sentence-embedding duplicate detection, and XGBoost scoring with SHAP explainability.",
  },
  {
    icon: <GitCompareArrows className="h-6 w-6" />,
    title: "Intelligent Comparison",
    description:
      "Sentence-level alignment with MPNet embeddings, cross-encoder similarity for critical sections, and Levenshtein token-level diff with change significance scoring.",
  },
  {
    icon: <FileOutput className="h-6 w-6" />,
    title: "Automated Reporting",
    description:
      "Generates structured reports with Summary, Observations, Non-compliance findings, and Recommendations. Template-driven output in JSON and PDF.",
  },
  {
    icon: <Brain className="h-6 w-6" />,
    title: "Confidence & Explainability",
    description:
      "Every stage emits confidence scores and explainability signals — SHAP for validation scoring, NLI checks for summaries, semantic significance for comparisons.",
  },
];

export default function FeaturesSection() {
  return (
    <section id="features" className="bg-surface py-20">
      <div className="mx-auto max-w-7xl px-6">
        <div className="mb-12 text-center">
          <p className="text-xs font-semibold text-gov-blue uppercase tracking-widest">
            Capabilities
          </p>
          <h2 className="mt-2 text-3xl font-bold text-navy-900">
            Core Platform Features
          </h2>
          <p className="mx-auto mt-3 max-w-2xl text-sm text-navy-500">
            Six ML-driven modules working together to automate the regulatory
            review lifecycle for Indian healthcare submissions.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {FEATURES.map((feature) => (
            <FeatureCard key={feature.title} {...feature} />
          ))}
        </div>
      </div>
    </section>
  );
}
