import { useCallback, useState } from "react";
import {
  ShieldCheck,
  Eye,
  EyeOff,
  Copy,
  CheckCircle2,
} from "lucide-react";
import Header from "@/components/layout/Header";
import Card, { CardHeader } from "@/components/ui/Card";
import Badge from "@/components/ui/Badge";
import Button from "@/components/ui/Button";
import ConfidenceScore from "@/components/ui/ConfidenceScore";
import LoadingState from "@/components/ui/LoadingState";
import { useApi } from "@/hooks/useApi";
import { fetchAnonymization } from "@/api/mock";
import type { PIIEntity } from "@/types";

const ENTITY_COLORS: Record<string, string> = {
  PERSON: "bg-blue-100 text-blue-800",
  DOB: "bg-purple-100 text-purple-800",
  AADHAAR: "bg-red-100 text-red-800",
  FACILITY: "bg-teal-100 text-teal-800",
  LOCATION: "bg-green-100 text-green-800",
  PHONE: "bg-orange-100 text-orange-800",
  EMAIL: "bg-pink-100 text-pink-800",
  DATE: "bg-indigo-100 text-indigo-800",
  REG_ID: "bg-amber-100 text-amber-800",
};

function highlightEntities(text: string, entities: PIIEntity[], masked: boolean): React.ReactNode[] {
  if (entities.length === 0) return [text];

  const sorted = [...entities].sort((a, b) => a.start - b.start);
  const parts: React.ReactNode[] = [];
  let lastEnd = 0;

  sorted.forEach((entity, idx) => {
    if (entity.start > lastEnd) {
      parts.push(text.slice(lastEnd, entity.start));
    }

    const colorClass = ENTITY_COLORS[entity.label] || "bg-yellow-100 text-yellow-800";

    parts.push(
      <span
        key={idx}
        className={`inline-block rounded px-1 py-0.5 text-sm font-medium ${masked ? "bg-navy-200 text-navy-500 tracking-widest font-mono" : colorClass}`}
        title={`${entity.label} (${Math.round(entity.confidence * 100)}%)`}
      >
        {masked ? "█".repeat(Math.min(entity.text.length, 12)) : entity.text}
      </span>
    );
    lastEnd = entity.end;
  });

  if (lastEnd < text.length) {
    parts.push(text.slice(lastEnd));
  }

  return parts;
}

export default function AnonymizationView() {
  const { data, loading } = useApi(useCallback(() => fetchAnonymization(), []));
  const [masked, setMasked] = useState(true);
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    if (data) {
      await navigator.clipboard.writeText(data.anonymizedText);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  return (
    <div>
      <Header
        title="Anonymization"
        subtitle="PII detection and masking for regulatory documents"
      />

      <div className="space-y-6 p-6">
        {loading ? (
          <LoadingState message="Running NER pipeline..." />
        ) : data ? (
          <>
            {/* Stats bar */}
            <div className="flex flex-wrap items-center gap-6 rounded-xl border border-border-subtle bg-surface-raised p-4 shadow-sm">
              <div className="flex items-center gap-2">
                <ShieldCheck className="h-5 w-5 text-gov-blue" />
                <span className="text-sm font-semibold text-navy-800">
                  {data.entityCount} PII Entities Detected
                </span>
              </div>
              <div className="h-6 w-px bg-border-subtle" />
              <span className="text-xs text-navy-500">
                Processed in {data.processingTimeMs}ms
              </span>
              <div className="ml-auto flex items-center gap-3">
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => setMasked(!masked)}
                >
                  {masked ? (
                    <Eye className="h-4 w-4" />
                  ) : (
                    <EyeOff className="h-4 w-4" />
                  )}
                  {masked ? "Show Original" : "Mask PII"}
                </Button>
                <Button variant="outline" size="sm" onClick={handleCopy}>
                  {copied ? (
                    <CheckCircle2 className="h-4 w-4 text-emerald-500" />
                  ) : (
                    <Copy className="h-4 w-4" />
                  )}
                  {copied ? "Copied" : "Copy"}
                </Button>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
              {/* Text panels */}
              <div className="lg:col-span-2 grid grid-cols-1 gap-6 md:grid-cols-2">
                <Card>
                  <CardHeader title="Original Text" />
                  <div className="max-h-[500px] overflow-y-auto rounded-lg bg-navy-50/50 p-4 font-mono text-sm leading-relaxed text-navy-800 whitespace-pre-wrap">
                    {highlightEntities(data.originalText, data.entities, false)}
                  </div>
                </Card>

                <Card>
                  <CardHeader title="Anonymized Text" />
                  <div className="max-h-[500px] overflow-y-auto rounded-lg bg-navy-50/50 p-4 font-mono text-sm leading-relaxed text-navy-800 whitespace-pre-wrap">
                    {masked
                      ? highlightEntities(data.originalText, data.entities, true)
                      : data.anonymizedText}
                  </div>
                </Card>
              </div>

              {/* Entity breakdown */}
              <Card>
                <CardHeader title="Detected Entities" />
                <div className="space-y-2">
                  {data.entities.map((entity, idx) => (
                    <div
                      key={idx}
                      className="flex items-center justify-between rounded-lg border border-border-subtle px-3 py-2"
                    >
                      <div className="min-w-0 flex-1">
                        <p className="truncate text-sm font-medium text-navy-800">
                          {masked ? "████████" : entity.text}
                        </p>
                        <Badge
                          variant={
                            entity.label === "AADHAAR" || entity.label === "PHONE"
                              ? "critical"
                              : entity.label === "PERSON"
                              ? "warning"
                              : "info"
                          }
                          size="sm"
                        >
                          {entity.label}
                        </Badge>
                      </div>
                      <ConfidenceScore
                        score={entity.confidence}
                        label=""
                        size="sm"
                      />
                    </div>
                  ))}
                </div>
              </Card>
            </div>
          </>
        ) : null}
      </div>
    </div>
  );
}
