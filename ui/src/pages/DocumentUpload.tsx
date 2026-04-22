import { useCallback, useState } from "react";
import { useDropzone } from "react-dropzone";
import { Upload, FileText, X, CheckCircle2 } from "lucide-react";
import Header from "@/components/layout/Header";
import Card from "@/components/ui/Card";
import Button from "@/components/ui/Button";
import ProgressBar from "@/components/ui/ProgressBar";
import { uploadDocument } from "@/api/mock";

interface QueuedFile {
  file: File;
  id: string;
  progress: number;
  status: "queued" | "uploading" | "done" | "error";
  documentId?: string;
}

export default function DocumentUpload() {
  const [files, setFiles] = useState<QueuedFile[]>([]);
  const [uploading, setUploading] = useState(false);

  const onDrop = useCallback((accepted: File[]) => {
    const newFiles: QueuedFile[] = accepted.map((file) => ({
      file,
      id: `${file.name}-${Date.now()}`,
      progress: 0,
      status: "queued",
    }));
    setFiles((prev) => [...prev, ...newFiles]);
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      "application/pdf": [".pdf"],
      "application/vnd.openxmlformats-officedocument.wordprocessingml.document": [".docx"],
      "text/plain": [".txt"],
    },
    maxSize: 25 * 1024 * 1024,
  });

  const removeFile = (id: string) => {
    setFiles((prev) => prev.filter((f) => f.id !== id));
  };

  const handleUpload = async () => {
    setUploading(true);
    for (const qf of files) {
      if (qf.status !== "queued") continue;
      setFiles((prev) =>
        prev.map((f) =>
          f.id === qf.id ? { ...f, status: "uploading" } : f
        )
      );
      try {
        const result = await uploadDocument(qf.file, (pct) => {
          setFiles((prev) =>
            prev.map((f) =>
              f.id === qf.id ? { ...f, progress: pct } : f
            )
          );
        });
        setFiles((prev) =>
          prev.map((f) =>
            f.id === qf.id
              ? { ...f, status: "done", progress: 100, documentId: result.documentId }
              : f
          )
        );
      } catch {
        setFiles((prev) =>
          prev.map((f) =>
            f.id === qf.id ? { ...f, status: "error" } : f
          )
        );
      }
    }
    setUploading(false);
  };

  const queuedCount = files.filter((f) => f.status === "queued").length;

  return (
    <div>
      <Header
        title="Document Upload"
        subtitle="Upload regulatory documents for processing"
      />

      <div className="mx-auto max-w-3xl space-y-6 p-6">
        {/* Drop zone */}
        <Card>
          <div
            {...getRootProps()}
            className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed p-12 transition-colors ${
              isDragActive
                ? "border-gov-blue bg-blue-50/50"
                : "border-navy-200 hover:border-navy-400 hover:bg-navy-50/30"
            }`}
          >
            <input {...getInputProps()} />
            <div className="rounded-full bg-navy-100 p-4">
              <Upload className="h-8 w-8 text-navy-500" />
            </div>
            <p className="mt-4 text-sm font-medium text-navy-700">
              {isDragActive
                ? "Drop files here..."
                : "Drag & drop documents, or click to browse"}
            </p>
            <p className="mt-1 text-xs text-navy-400">
              PDF, DOCX, TXT up to 25 MB
            </p>
          </div>
        </Card>

        {/* File list */}
        {files.length > 0 && (
          <Card>
            <div className="space-y-3">
              {files.map((qf) => (
                <div
                  key={qf.id}
                  className="flex items-center gap-3 rounded-lg border border-border-subtle p-3"
                >
                  <div className="rounded-lg bg-navy-50 p-2">
                    {qf.status === "done" ? (
                      <CheckCircle2 className="h-5 w-5 text-emerald-500" />
                    ) : (
                      <FileText className="h-5 w-5 text-navy-400" />
                    )}
                  </div>
                  <div className="flex-1 min-w-0">
                    <p className="truncate text-sm font-medium text-navy-800">
                      {qf.file.name}
                    </p>
                    <p className="text-xs text-navy-400">
                      {(qf.file.size / 1024 / 1024).toFixed(2)} MB
                      {qf.documentId && (
                        <span className="ml-2 text-emerald-600">
                          ID: {qf.documentId}
                        </span>
                      )}
                    </p>
                    {qf.status === "uploading" && (
                      <div className="mt-2">
                        <ProgressBar value={qf.progress} size="sm" color="blue" />
                      </div>
                    )}
                  </div>
                  {qf.status === "queued" && (
                    <button
                      onClick={() => removeFile(qf.id)}
                      className="rounded p-1 text-navy-400 hover:bg-navy-50 hover:text-navy-600"
                    >
                      <X className="h-4 w-4" />
                    </button>
                  )}
                </div>
              ))}
            </div>

            {queuedCount > 0 && (
              <div className="mt-4 flex justify-end">
                <Button onClick={handleUpload} loading={uploading}>
                  Upload {queuedCount} {queuedCount === 1 ? "File" : "Files"}
                </Button>
              </div>
            )}
          </Card>
        )}
      </div>
    </div>
  );
}
