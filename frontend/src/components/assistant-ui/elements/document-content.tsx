import { ErrorState } from "@/components/error-state";
import { useEffect, useState, type FC } from "react";
import type { DocumentResult } from "../generated-output";
import { DownloadIcon, EyeIcon, EyeOffIcon, FileTextIcon } from "lucide-react";

const EXPIRED_MESSAGE = "This file has expired. Ask me to create it again.";
const FAILED_MESSAGE = "The file could not be loaded. Check your connection and try again.";

class ExpiredError extends Error {
  constructor() {
    super(EXPIRED_MESSAGE);
  }
}

const formatSize = (bytes: number) =>
  bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / 1048576).toFixed(1)} MB`;

async function fetchFile(url: string): Promise<Blob> {
  let response: Response;
  try {
    response = await fetch(url);
  } catch {
    throw new Error(FAILED_MESSAGE);
  }
  if (response.status === 404) throw new ExpiredError();
  if (!response.ok) throw new Error(FAILED_MESSAGE);
  return response.blob();
}

export const DocumentContent: FC<{ result: DocumentResult }> = ({ result }) => {
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [busy, setBusy] = useState<"preview" | "download" | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const expiresAt = result.expires_at;
  const [expired, setExpired] = useState(() => Date.now() / 1000 >= expiresAt);

  useEffect(() => {
    let timer: number;
    const scheduleExpiry = () => {
      const remaining = expiresAt * 1000 - Date.now();
      setExpired(remaining <= 0);
      if (remaining > 0) timer = window.setTimeout(scheduleExpiry, Math.min(remaining, 2_147_483_647));
    };
    scheduleExpiry();
    return () => window.clearTimeout(timer);
  }, [expiresAt]);

  useEffect(
    () => () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    },
    [previewUrl],
  );

  const run = async (kind: "preview" | "download", task: () => Promise<void>) => {
    setBusy(kind);
    setProblem(null);
    try {
      await task();
    } catch (error) {
      if (error instanceof ExpiredError) setExpired(true);
      setProblem(error instanceof ExpiredError ? EXPIRED_MESSAGE : FAILED_MESSAGE);
    } finally {
      setBusy(null);
    }
  };

  const togglePreview = () => {
    if (previewUrl) {
      setPreviewUrl(null);
      return;
    }
    void run("preview", async () => {
      setPreviewUrl(URL.createObjectURL(await fetchFile(`${result.url}?inline=true`)));
    });
  };

  const download = () =>
    void run("download", async () => {
      const href = URL.createObjectURL(await fetchFile(result.url));
      const link = document.createElement("a");
      link.href = href;
      link.download = result.filename;
      document.body.append(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(href), 30_000);
    });

  const showPreview = previewUrl !== null && !expired;
  return (
    <>
      <div className="generated-document-header">
        <FileTextIcon className="text-muted-foreground size-8 shrink-0" aria-hidden="true" />
        <div className="min-w-0 flex-[1_1_12rem]">
          <p className="font-semibold">{result.title}</p>
          <p className="text-muted-foreground text-sm">
            {result.format.toUpperCase()} · {formatSize(result.size)}
            {!expired && ` · Expires ${new Date(expiresAt * 1000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}`}
          </p>
        </div>
        {!expired && (
          <div className="generated-document-actions">
            {result.format === "pdf" && (
              <button
                type="button"
                onClick={togglePreview}
                disabled={busy !== null}
                aria-expanded={showPreview}
                className="generated-action"
              >
                {showPreview ? <EyeOffIcon className="size-4" /> : <EyeIcon className="size-4" />}
                {busy === "preview" ? "Loading…" : showPreview ? "Hide preview" : "Preview"}
              </button>
            )}
            <button
              type="button"
              onClick={download}
              disabled={busy !== null}
              className="generated-action generated-action-primary"
            >
              <DownloadIcon className="size-4" aria-hidden="true" />
              {busy === "download" ? "Preparing…" : "Download"}
            </button>
          </div>
        )}
      </div>
      {(problem || expired) && (
        <ErrorState
          title={expired ? "This file has expired." : "Could not load the file."}
          detail={expired ? "Ask the tutor to recreate it." : "Check your connection and try again."}
        />
      )}
      {showPreview && (
        <iframe
          title={`Preview of ${result.title}`}
          src={previewUrl}
          className="generated-document-preview"
        />
      )}
      {!showPreview && result.outline.length > 0 && (
        <ol className="generated-document-outline">
          {result.outline.map((section, index) => (
            <li key={`${index}-${section.heading}`}>{section.heading}</li>
          ))}
        </ol>
      )}
    </>
  );
};
