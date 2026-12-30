import { useEffect, useState, type FC, type ReactNode } from "react";
import { useAuiState, type ToolCallMessagePartProps } from "@assistant-ui/react";
import { ThinkingIndicator } from "./thinking-indicator";
import { TypingIndicator } from "./typing-indicator";
import { ToolCall } from "./tool-call";
import { ToolTimeline } from "./tool-timeline";
import { WebSearch } from "./web-search";

const SHORT_WAIT_SECONDS = 3;

export const AssistantWaiting: FC = () => {
  const running = useAuiState((s) => s.message.status?.type === "running");
  const messageId = useAuiState((s) => s.message.id);
  const parts = useAuiState((s) => s.message.parts);
  const [elapsed, setElapsed] = useState(0);
  const last = parts[parts.length - 1];
  const pendingTool = [...parts].reverse().find((part) => part.type === "tool-call" && part.result === undefined);
  const waiting = running && (!last || last.type !== "text") && !pendingTool;

  useEffect(() => {
    if (!waiting) return;
    setElapsed(0);
    const started = performance.now();
    const timer = window.setInterval(() => {
      setElapsed(Math.floor((performance.now() - started) / 1000));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [messageId, waiting]);

  if (!waiting) return null;
  if (last?.type === "reasoning") return <ThinkingIndicator label="Thinking" className="my-2" role="status" />;
  return elapsed < SHORT_WAIT_SECONDS
    ? <TypingIndicator variant="bare" className="my-2" />
    : <ThinkingIndicator label="Waiting for response" elapsed={`${elapsed}s`} className="my-2" role="status" />;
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
