import { useCallback } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Lightbulb,
} from "lucide-react";
import Header from "@/components/layout/Header";
import Card, { CardHeader } from "@/components/ui/Card";
import ConfidenceScore from "@/components/ui/ConfidenceScore";
import Badge from "@/components/ui/Badge";
import LoadingState from "@/components/ui/LoadingState";
import { useApi } from "@/hooks/useApi";
import { fetchSummarization } from "@/api/mock";
import type { SummarySection } from "@/types";

function SectionList({
  sections,
  icon: Icon,
  iconColor,
}: {
  sections: SummarySection[];
  icon: typeof AlertTriangle;
  iconColor: string;
}) {
  return (
    <div className="space-y-3">
      {sections.map((section, idx) => (
        <div
          key={idx}
          className="rounded-lg border border-border-subtle p-4"
        >
          <div className="flex items-start gap-3">
            <div className={`mt-0.5 rounded-md p-1.5 ${iconColor}`}>
              <Icon className="h-4 w-4" />
            </div>
            <div className="flex-1">
              <div className="flex items-center justify-between">
                <h4 className="text-sm font-semibold text-navy-800">
                  {section.title}
                </h4>
                <ConfidenceScore
                  score={section.confidence}
                  label=""
                  size="sm"
                />
              </div>
              <p className="mt-2 text-sm leading-relaxed text-navy-600">
                {section.content}
              </p>
            </div>
          </div>
        </div>
      ))}
    </div>
  );
}

export default function SummarizationPanel() {
  const { data, loading } = useApi(useCallback(() => fetchSummarization(), []));

  return (
    <div>
      <Header
        title="Summarization"
        subtitle="Structured summary with key findings, recommendations, and regulatory references"
      />

      <div className="space-y-6 p-6">
        {loading ? (
          <LoadingState message="Generating summary with BigBird-PEGASUS..." />
        ) : data ? (
          <>
            {/* Summary overview */}
            <Card>
              <div className="flex items-start gap-6">
                <div className="flex-1">
                  <CardHeader
                    title="Executive Summary"
                    subtitle={`Processed in ${(data.processingTimeMs / 1000).toFixed(1)}s`}
                  />
                  <p className="text-sm leading-relaxed text-navy-700">
                    {data.summary}
                  </p>
                </div>
                <div className="shrink-0 border-l border-border-subtle pl-6">
                  <ConfidenceScore
                    score={data.confidenceScore}
                    label="Overall Confidence"
                    size="lg"
                  />
                </div>
              </div>
            </Card>

            {/* Sections */}
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
              {/* Key findings */}
              <Card>
                <CardHeader
                  title="Key Findings"
                  action={
                    <Badge variant="info" size="sm">
                      {data.keyFindings.length} found
                    </Badge>
                  }
                />
                <SectionList
                  sections={data.keyFindings}
                  icon={CheckCircle2}
                  iconColor="bg-blue-50 text-gov-blue"
                />
              </Card>

              {/* Risk indicators */}
              <Card>
                <CardHeader
                  title="Risk Indicators"
                  action={
                    <Badge variant="critical" size="sm">
                      {data.riskIndicators.length} flagged
                    </Badge>
                  }
                />
                <SectionList
                  sections={data.riskIndicators}
                  icon={AlertTriangle}
                  iconColor="bg-red-50 text-red-600"
                />
              </Card>

              {/* Recommendations */}
              <Card>
                <CardHeader
                  title="Recommendations"
                  action={
                    <Badge variant="success" size="sm">
                      {data.recommendations.length} items
                    </Badge>
                  }
                />
                <SectionList
                  sections={data.recommendations}
                  icon={Lightbulb}
                  iconColor="bg-amber-50 text-amber-600"
                />
              </Card>
            </div>
          </>
        ) : null}
      </div>
    </div>
  );
}
