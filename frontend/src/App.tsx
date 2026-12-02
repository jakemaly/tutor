import { useCallback, useEffect, useRef, useState } from "react";
import { AssistantRuntimeProvider, useAui, useAuiState } from "@assistant-ui/react";
import { useDataStreamRuntime } from "@assistant-ui/react-data-stream";
import { Thread } from "@/components/assistant-ui/elements/thread.aui";
import {
  friendlyError,
  STALL_SECONDS,
  STALLED_MESSAGE,
  stalledMessageIds,
  type ServerRejection,
} from "@/lib/chat-errors";

export default function App() {
  // Remounting gives New chat a fresh runtime; saved threads are a later workstream.
  const [session, setSession] = useState(0);

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Tutor home">Tutor</a>
        <button className="new-chat-button" onClick={() => setSession((value) => value + 1)}>
          <span aria-hidden="true">＋</span> New chat
        </button>
      </header>
      <ChatSession key={session} />
    </main>
  );
}

function ChatSession() {
  const [error, setError] = useState<string | null>(null);
  // Remembers why the server rejected the latest request, so onError can explain it clearly.
  const rejection = useRef<ServerRejection | null>(null);
  const runtime = useDataStreamRuntime({
    api: "/api/chat",
    protocol: "data-stream",
    // Successful responses clear old errors; rejected ones are read so the learner sees why.
    onResponse: async (response) => {
      if (response.ok) {
        rejection.current = null;
        setError(null);
        return;
      }
      const info: ServerRejection = {
        status: response.status,
        requestId: response.headers.get("x-request-id") ?? undefined,
      };
      try {
        const body = await response.clone().json();
        if (typeof body?.detail === "string") info.detail = body.detail;
        if (typeof body?.code === "string") info.code = body.code;
        if (typeof body?.request_id === "string") info.requestId = body.request_id;
      } catch {
        // Non-JSON error body (e.g. a proxy page); the status code is still enough.
      }
      rejection.current = info;
    },
    onError: (cause) => {
      // Developers get the technical cause in the browser console; learners get the sentence.
      console.error("[chat] request failed", {
        status: rejection.current?.status,
        code: rejection.current?.code,
        requestId: rejection.current?.requestId,
        cause: cause instanceof Error ? cause.message : String(cause),
      });
      setError(friendlyError(cause, rejection.current));
      rejection.current = null;
    },
  });

  // Shown in the banner when the watchdog ends an answer whose connection silently died.
  const handleStall = useCallback(() => setError(STALLED_MESSAGE), []);

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <StalledStreamWatchdog onStall={handleStall} />
      <section className="chat-panel" aria-label="Chat">
        {error && (
          <div className="error-banner" role="alert">
            <span>{error}</span>
            <button className="error-dismiss" onClick={() => setError(null)} aria-label="Dismiss error">×</button>
          </div>
        )}
        <Thread />
      </section>
    </AssistantRuntimeProvider>
  );
}

// A dropped connection can leave the stream open with no more data, so the answer would spin
// forever. If a running answer gets no new text for STALL_SECONDS, end it and explain why.
function StalledStreamWatchdog({ onStall }: { onStall: () => void }) {
  const aui = useAui();
  const isRunning = useAuiState((s) => s.thread.isRunning);
  const lastMessageId = useAuiState((s) => s.thread.messages.at(-1)?.id ?? "");
  // Grows as streamed text arrives, which restarts the countdown below.
  const progress = useAuiState((s) => JSON.stringify(s.thread.messages.at(-1) ?? null).length);

  useEffect(() => {
    if (!isRunning) return;
    const timer = setTimeout(() => {
      console.error("[chat] stream stalled", { seconds: STALL_SECONDS, messageId: lastMessageId });
      stalledMessageIds.add(lastMessageId);
      aui.thread().cancelRun();
      onStall();
    }, STALL_SECONDS * 1000);
    return () => clearTimeout(timer);
  }, [isRunning, progress, lastMessageId, aui, onStall]);

  return null;
}
