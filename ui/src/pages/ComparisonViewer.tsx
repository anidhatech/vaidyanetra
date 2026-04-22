import { useCallback } from "react";
import {
  Plus,
  Minus,
  PenLine,
  GitCompareArrows,
} from "lucide-react";
import Header from "@/components/layout/Header";
import Card, { CardHeader } from "@/components/ui/Card";
import Badge from "@/components/ui/Badge";
import ConfidenceScore from "@/components/ui/ConfidenceScore";
import LoadingState from "@/components/ui/LoadingState";
import { useApi } from "@/hooks/useApi";
import { fetchComparison } from "@/api/mock";
import type { DiffEntry } from "@/types";

function DiffLine({ entry }: { entry: DiffEntry }) {
  if (entry.type === "unchanged" && !entry.sourceText) {
    return <div className="h-3" />;
  }

  const styles = {
    added: "diff-added",
    removed: "diff-removed",
    modified: "diff-modified",
    unchanged: "",
  };

  const icons = {
    added: <Plus className="h-3.5 w-3.5 text-emerald-600" />,
    removed: <Minus className="h-3.5 w-3.5 text-red-600" />,
    modified: <PenLine className="h-3.5 w-3.5 text-amber-600" />,
    unchanged: <span className="w-3.5" />,
  };

  return (
    <div className={`flex gap-2 rounded px-3 py-1.5 text-sm ${styles[entry.type]}`}>
      <span className="mt-0.5 shrink-0">{icons[entry.type]}</span>
      <div className="flex-1 min-w-0">
        {entry.type === "modified" ? (
          <div className="space-y-1">
            <p className="text-red-700 line-through">{entry.sourceText}</p>
            <p className="text-emerald-700">{entry.targetText}</p>
          </div>
        ) : entry.type === "removed" ? (
          <p>{entry.sourceText}</p>
        ) : entry.type === "added" ? (
          <p>{entry.targetText}</p>
        ) : (
          <p className="text-navy-600">{entry.sourceText}</p>
        )}
      </div>
      {entry.significance > 0 && (
        <span
          className={`shrink-0 self-start rounded px-1.5 py-0.5 text-[10px] font-semibold ${
            entry.significance >= 0.9
              ? "bg-red-100 text-red-700"
              : entry.significance >= 0.7
              ? "bg-amber-100 text-amber-700"
              : "bg-blue-100 text-blue-700"
          }`}
        >
          {Math.round(entry.significance * 100)}%
        </span>
      )}
    </div>
  );
}

export default function ComparisonViewer() {
  const { data, loading } = useApi(useCallback(() => fetchComparison(), []));

  return (
    <div>
      <Header
        title="Document Comparison"
        subtitle="Side-by-side diff with semantic change significance"
      />

      <div className="space-y-6 p-6">
        {loading ? (
          <LoadingState message="Computing semantic alignment..." />
        ) : data ? (
          <>
            {/* Stats bar */}
            <div className="flex flex-wrap items-center gap-4 rounded-xl border border-border-subtle bg-surface-raised p-4 shadow-sm">
              <div className="flex items-center gap-2">
                <GitCompareArrows className="h-5 w-5 text-gov-blue" />
                <span className="text-sm font-semibold text-navy-800">
                  {data.totalChanges} Changes Detected
                </span>
              </div>
              <div className="h-6 w-px bg-border-subtle" />
              <div className="flex items-center gap-3">
                <Badge variant="success">
                  <Plus className="mr-1 h-3 w-3" />
                  {data.additions} added
                </Badge>
                <Badge variant="critical">
                  <Minus className="mr-1 h-3 w-3" />
                  {data.deletions} removed
                </Badge>
                <Badge variant="warning">
                  <PenLine className="mr-1 h-3 w-3" />
                  {data.modifications} modified
                </Badge>
              </div>
              <div className="ml-auto flex items-center gap-4">
                <span className="text-xs text-navy-500">
                  {(data.processingTimeMs / 1000).toFixed(1)}s
                </span>
                <ConfidenceScore
                  score={data.similarityScore}
                  label="Similarity"
                  size="sm"
                />
              </div>
            </div>

            {/* Diff view */}
            <Card padding="none">
              <div className="border-b border-border-subtle px-6 py-3">
                <div className="grid grid-cols-2 gap-4 text-xs font-semibold text-navy-500 uppercase tracking-wide">
                  <span>Previous Version</span>
                  <span>Current Version</span>
                </div>
              </div>

              <div className="divide-y divide-border-subtle">
                {data.diffs.map((entry, idx) => {
                  if (entry.type === "unchanged" && !entry.sourceText) {
                    return <div key={idx} className="h-2 bg-navy-50/30" />;
                  }

                  return (
                    <div key={idx} className="grid grid-cols-2 gap-0 text-sm">
                      {/* Source side */}
                      <div
                        className={`border-r border-border-subtle px-4 py-2 ${
                          entry.type === "removed"
                            ? "bg-red-50"
                            : entry.type === "modified"
                            ? "bg-amber-50/50"
                            : entry.type === "added"
                            ? "bg-gray-50"
                            : ""
                        }`}
                      >
                        <div className="flex items-start gap-2">
                          <span className="mt-0.5 w-6 shrink-0 text-right text-xs text-navy-400">
                            {entry.lineNumber}
                          </span>
                          {entry.type === "added" ? (
                            <span className="text-navy-300 italic">—</span>
                          ) : entry.type === "removed" ? (
                            <p className="text-red-700 line-through">
                              {entry.sourceText}
                            </p>
                          ) : entry.type === "modified" ? (
                            <p className="text-amber-800">{entry.sourceText}</p>
                          ) : (
                            <p className="text-navy-600">{entry.sourceText}</p>
                          )}
                        </div>
                      </div>

                      {/* Target side */}
                      <div
                        className={`px-4 py-2 ${
                          entry.type === "added"
                            ? "bg-emerald-50"
                            : entry.type === "modified"
                            ? "bg-amber-50/50"
                            : entry.type === "removed"
                            ? "bg-gray-50"
                            : ""
                        }`}
                      >
                        <div className="flex items-start gap-2">
                          <span className="mt-0.5 w-6 shrink-0 text-right text-xs text-navy-400">
                            {entry.lineNumber}
                          </span>
                          {entry.type === "removed" ? (
                            <span className="text-navy-300 italic">—</span>
                          ) : entry.type === "added" ? (
                            <p className="text-emerald-700 font-medium">
                              {entry.targetText}
                            </p>
                          ) : entry.type === "modified" ? (
                            <p className="text-amber-800 font-medium">
                              {entry.targetText}
                            </p>
                          ) : (
                            <p className="text-navy-600">{entry.targetText}</p>
                          )}
                          {entry.significance > 0 && (
                            <span
                              className={`ml-auto shrink-0 rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                                entry.significance >= 0.9
                                  ? "bg-red-100 text-red-700"
                                  : entry.significance >= 0.7
                                  ? "bg-amber-100 text-amber-700"
                                  : "bg-blue-100 text-blue-700"
                              }`}
                            >
                              {Math.round(entry.significance * 100)}%
                            </span>
                          )}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </Card>
          </>
        ) : null}
      </div>
    </div>
  );
}
