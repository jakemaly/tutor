import { useEffect, useState, type FC, type ReactNode } from "react";
import { useAuiState, type ToolCallMessagePartProps } from "@assistant-ui/react";
import { ThinkingIndicator } from "./thinking-indicator";
import { RotatingModalIndicator, RotatingThinkingIndicator } from "./thinking-phrases";
import { TypingIndicator } from "./typing-indicator";
import { ToolCall } from "./tool-call";
import { ToolTimeline } from "./tool-timeline";
import { WebSearch } from "./web-search";

type ModelStatus = {
  stage: string;
  request_startup?: boolean;
  detail?: string;
  gpu?: string;
  gpu_memory_mib?: number;
  provider?: string;
  region?: string;
  weights_source?: string;
  quantization?: string;
  service?: { queued: number; containers: number; running: number };
  events?: { label: string; at: string | null }[];
};
const LABELS: Record<string, string> = {
  starting: "Starting GPU", loading: "Loading model",
  warming: "Warming up model", creating_snapshot: "Creating snapshot",
  restoring: "Restoring snapshot", ready: "Preparing answer", failed: "Model startup failed",
};
const SHORT_WAIT_SECONDS = 3;

export const AssistantWaiting: FC = () => {
  const running = useAuiState((s) => s.message.status?.type === "running");
  const messageId = useAuiState((s) => s.message.id);
  const parts = useAuiState((s) => s.message.parts);
  const [status, setStatus] = useState<ModelStatus | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const last = parts[parts.length - 1];
  const pendingTool = [...parts].reverse().find((part) => part.type === "tool-call" && part.result === undefined);
  const waiting = running && (!last || last.type !== "text");
  const isToolPending = !!pendingTool;

  useEffect(() => {
    if (!waiting || isToolPending) return;
    setElapsed(0);
    const started = performance.now();
    const timer = window.setInterval(() => {
      setElapsed(Math.floor((performance.now() - started) / 1000));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [messageId, waiting, isToolPending]);

  const observeStartup = waiting && !last;
  useEffect(() => {
    if (!observeStartup) return;
    setStatus(null);
    const abort = new AbortController();
    let timer: number | undefined;
    const update = async () => {
      try {
        const response = await fetch(`/api/model-status?message_id=${encodeURIComponent(messageId)}`, { signal: abort.signal });
        if (!abort.signal.aborted) setStatus(response.ok ? await response.json() as ModelStatus : { stage: "unavailable" });
      } catch {
        if (!abort.signal.aborted) setStatus({ stage: "unavailable" });
      }
      if (!abort.signal.aborted) {
        timer = window.setTimeout(() => void update(), 3000);
      }
    };
    void update();
    return () => { abort.abort(); window.clearTimeout(timer); };
  }, [messageId, observeStartup]);

  if (!waiting) return null;
  if (pendingTool) return null;
  const modelIsReady = status?.stage === "ready" || last?.type === "reasoning";
  // Service-level startup events cannot be attributed to an individual chat request.
  const startupObserved = !!status && status.request_startup === true
    && ["starting", "loading", "warming", "creating_snapshot", "restoring", "failed"].includes(status.stage);
  const gpuQueueObserved = !!status?.service && status.service.queued > 0
    && status.service.containers === 0 && status.service.running === 0;
  if (!modelIsReady && !startupObserved && !gpuQueueObserved) {
    return elapsed < SHORT_WAIT_SECONDS
      ? <TypingIndicator variant="bare" className="my-2" />
      : <ThinkingIndicator label="Waiting for response" elapsed={`${elapsed}s`} className="my-2" />;
  }
  const label = startupObserved && status ? (LABELS[status.stage] ?? "Starting model") : "Waiting for a GPU";
  const gpu = status?.gpu && status.gpu_memory_mib
    ? `${status.gpu} (${(status.gpu_memory_mib / 1024).toFixed(1)} GiB)` : status?.gpu;
  const location = [gpu, status?.provider, status?.region].filter(Boolean).join(" · ");
  return <div className="my-2" role="status" aria-live="polite">
    {modelIsReady
      ? <RotatingThinkingIndicator key={messageId} elapsed={elapsed > 0 ? `${elapsed}s` : undefined} />
      : <RotatingModalIndicator key={`${messageId}-${label}`} label={label} elapsed={elapsed > 0 ? `${elapsed}s` : undefined} />}
    {!modelIsReady && status && <details className="text-muted-foreground mt-2 text-xs [overflow-wrap:anywhere]" data-slot="modal-telemetry">
      <summary className="cursor-pointer rounded-sm focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Startup details</summary>
      <div className="mt-1 space-y-1">
      {gpuQueueObserved && !startupObserved ? <p>Modal has not started a GPU container yet.</p> : status.detail ? <p className="text-foreground/80">{status.detail}</p> :
        <p>{status.stage === "unavailable" ? "Modal telemetry is unavailable." : "No startup event received yet."}</p>}
      {location && <p>GPU: {location}</p>}
      {status.weights_source && <p>Weights: {status.weights_source}</p>}
      {status.quantization && <p>Quantization: {status.quantization}</p>}
      {status.service && <p>Modal service: {status.service.queued} queued · {status.service.running} running · {status.service.containers} {status.service.containers === 1 ? "container" : "containers"}</p>}
      {status.events && status.events.length > 0 && <ol aria-label="Recent startup events" className="space-y-0.5 pt-1">
        {status.events.slice(-4).map((event, index) => <li key={`${event.at}-${index}`}>
          {event.at && <time className="mr-2 tabular-nums" dateTime={event.at}>{new Date(event.at).toLocaleTimeString()}</time>}
          {event.label}
        </li>)}
      </ol>}
      </div>
    </details>}
  </div>;
};


export function ActivityGroup({ groupKey, indices, children }: { groupKey: string | undefined; indices: number[]; children?: ReactNode }) {
  const [open, setOpen] = useState(false);
  const parts = useAuiState((s) => s.message.parts);
  const visible = indices.filter((index) => {
    const part = parts[index];
    return part?.type === "tool-call" && !(part.result && typeof part.result === "object" && "skipped" in part.result && part.result.skipped);
  });
  if (!groupKey) return <>{children}</>;
  if (!visible.length) return null;
  const activePart = visible.map((index) => parts[index]).find((part) => {
    return part?.type === "tool-call" && part.result === undefined && part.status?.type === "running";
  });
  const activeLabel = activePart?.type === "tool-call" && activePart.toolName === "web_search"
    ? "Searching the web" : activePart?.type === "tool-call" && activePart.toolName === "load_skill"
      ? "Preparing teaching guidance" : "Working";
  return <ToolTimeline streaming={!!activePart} open={open} onOpenChange={setOpen} activeLabel={activeLabel} restingLabel={`${visible.length} ${visible.length === 1 ? "step" : "steps"}`} className="my-2 max-w-none">{children}</ToolTimeline>;
}

export const SkillToolStatus: FC<ToolCallMessagePartProps<{ name?: string }, { loaded: boolean }>> = ({ args, result, status, isError }) => {
  const [open, setOpen] = useState(false);
  const cancelled = status.type === "incomplete" && status.reason === "cancelled";
  const failed = !cancelled && (!!isError || result?.loaded === false || status.type === "incomplete");
  return <ToolCall cancelled={cancelled} label={cancelled ? "Guidance cancelled" : failed ? "Guidance unavailable" : "Guidance ready"} activeLabel="Preparing guidance" query={args.name || ""} request={args.name || ""} result={cancelled ? "Cancelled." : failed ? "Could not load guidance." : "Teaching guidance prepared."} running={status.type === "running"} failed={failed} open={open} onOpenChange={setOpen} />;
};

type SearchResult = { title: string; url: string };
export const WebSearchToolStatus: FC<ToolCallMessagePartProps<{ query?: string }, { results: SearchResult[]; skipped?: boolean }>> = ({ args, result, status, isError }) => {
  if (result?.skipped) return null;
  const cancelled = status.type === "incomplete" && status.reason === "cancelled";
  const failed = !cancelled && (!!isError || status.type === "incomplete");
  const results = (result?.results ?? []).flatMap((item) => {
    try {
      const url = new URL(item.url);
      if (!["http:", "https:"].includes(url.protocol)) return [];
      return [{ title: item.title, domain: url.hostname, url: url.href }];
    } catch { return []; }
  });
  return <div className="my-1">{cancelled ? <p className="text-muted-foreground text-sm">Search cancelled</p> : failed ? <p className="text-destructive text-sm">Search failed</p> : <WebSearch query={args.query || ""} results={results} searching={!result} />}</div>;
};
