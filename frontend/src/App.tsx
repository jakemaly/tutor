import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { ArrowLeftIcon, PenLineIcon } from "lucide-react";
import {
  AssistantRuntimeProvider,
  useAui,
  useAuiState,
  useRemoteThreadListRuntime,
} from "@assistant-ui/react";
import { useDataStreamRuntime } from "@assistant-ui/react-data-stream";
import { attachmentAdapter } from "@/lib/attachments";
import { Thread } from "@/components/assistant-ui/elements/thread.aui";
import {
  friendlyError,
  STALL_SECONDS,
  STALLED_MESSAGE,
  stalledMessageIds,
  type ServerRejection,
} from "@/lib/chat-errors";
import { ThreadListSidebar } from "@/components/threadlist-sidebar.aui";
import {
  SavedThreadHistoryAdapter,
  SavedThreadListAdapter,
} from "@/lib/saved-threads";
import {
  SidebarInset,
  SidebarProvider,
  SidebarTrigger,
  useSidebar,
} from "@/components/ui/sidebar";
import { TooltipProvider } from "@/components/ui/tooltip";

// tldraw is large, so it loads only when the learner opens the whiteboard.
const WhiteboardPanel = lazy(() => import("@/components/whiteboard/whiteboard-panel"));

type SplitAxis = "landscape" | "portrait";

const DEFAULT_CHAT_SIZES: Record<SplitAxis, number> = { landscape: 28, portrait: 30 };
const MIN_CHAT_SIZE = 20;
const MAX_CHAT_SIZE = 45;

export default function App() {
  const [error, setError] = useState<string | null>(null);
  const rejection = useRef<ServerRejection | null>(null);
  const handleStall = useCallback(() => setError(STALLED_MESSAGE), []);
  const [whiteboardOpen, setWhiteboardOpen] = useState(false);
  const [chatSizes, setChatSizes] = useState(DEFAULT_CHAT_SIZES);
  const [isPortrait, setIsPortrait] = useState(
    () => typeof window !== "undefined" && window.matchMedia("(orientation: portrait)").matches,
  );
  const workspaceRef = useRef<HTMLDivElement>(null);
  const dividerDrag = useRef<{ pointerId: number; axis: SplitAxis } | null>(null);
  const adapter = useMemo(
    () =>
      Object.assign(new SavedThreadListAdapter(), {
        unstable_useAdapters: useSavedRuntimeAdapters,
      }),
    [],
  );
  const runtime = useRemoteThreadListRuntime({
    adapter,
    runtimeHook: function useTutorRuntime() {
      const aui = useAui();
      return useDataStreamRuntime({
        api: "/api/chat",
        protocol: "data-stream",
        body: async () => ({ thread_id: (await aui.threadListItem.initialize()).remoteId }),
        adapters: { attachments: attachmentAdapter },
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
            // Non-JSON error body; the status code is still enough.
          }
          rejection.current = info;
        },
        onError: (cause) => {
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
    },
  });

  useEffect(() => {
    const orientation = window.matchMedia("(orientation: portrait)");
    const updateOrientation = () => setIsPortrait(orientation.matches);
    orientation.addEventListener("change", updateOrientation);
    return () => orientation.removeEventListener("change", updateOrientation);
  }, []);

  const toggleWhiteboard = () => {
    if (!whiteboardOpen) setChatSizes({ ...DEFAULT_CHAT_SIZES });
    setWhiteboardOpen(!whiteboardOpen);
  };

  const resizeChat = (axis: SplitAxis, size: number) => {
    setChatSizes((current) => ({
      ...current,
      [axis]: Math.max(MIN_CHAT_SIZE, Math.min(MAX_CHAT_SIZE, size)),
    }));
  };

  const onDividerPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    dividerDrag.current = {
      pointerId: event.pointerId,
      axis: isPortrait ? "portrait" : "landscape",
    };
    event.currentTarget.setPointerCapture(event.pointerId);
  };

  const onDividerPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dividerDrag.current;
    const bounds = workspaceRef.current?.getBoundingClientRect();
    if (!drag || drag.pointerId !== event.pointerId || !bounds) return;

    const total = drag.axis === "portrait" ? bounds.height : bounds.width;
    if (!total) return;
    const size =
      drag.axis === "portrait" ? event.clientY - bounds.top : bounds.right - event.clientX;
    resizeChat(drag.axis, (size / total) * 100);
  };

  const onDividerPointerUp = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (dividerDrag.current?.pointerId === event.pointerId) dividerDrag.current = null;
  };

  const onDividerKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    const axis: SplitAxis = isPortrait ? "portrait" : "landscape";
    const growsChat = isPortrait ? event.key === "ArrowUp" : event.key === "ArrowLeft";
    const shrinksChat = isPortrait ? event.key === "ArrowDown" : event.key === "ArrowRight";
    if (!growsChat && !shrinksChat) return;
    event.preventDefault();
    resizeChat(axis, chatSizes[axis] + (growsChat ? 2 : -2));
  };

  const startNewChat = () => {
    setError(null);
    void runtime.threads.switchToNewThread().catch((cause: unknown) => {
      setError(cause instanceof Error ? cause.message : String(cause));
    });
  };

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <StalledStreamWatchdog onStall={handleStall} />
      <TooltipProvider>
        <SidebarProvider defaultOpen={false} className="app-shell">
          <ThreadListSidebar />
          <SidebarInset className="app-main">
            <ChatControls onNewChat={startNewChat} whiteboardOpen={whiteboardOpen} onToggleWhiteboard={toggleWhiteboard} />
            {error && (
              <div className="error-banner" role="alert">
                <span>{error}</span>
                <button
                  className="error-dismiss"
                  onClick={() => setError(null)}
                  aria-label="Dismiss error"
                >
                  ×
                </button>
              </div>
            )}
            <div
              ref={workspaceRef}
              className={`workspace-split${whiteboardOpen ? " has-whiteboard" : ""}`}
            >
              {whiteboardOpen && (
                <Suspense
                  fallback={<div className="whiteboard-panel whiteboard-loading">Loading whiteboard…</div>}
                >
                  <WhiteboardPanel />
                </Suspense>
              )}
              {whiteboardOpen && (
                <div
                  className="workspace-divider"
                  role="separator"
                  aria-label={isPortrait ? "Resize chat pane height" : "Resize chat pane width"}
                  aria-orientation={isPortrait ? "horizontal" : "vertical"}
                  aria-valuemin={MIN_CHAT_SIZE}
                  aria-valuemax={MAX_CHAT_SIZE}
                  aria-valuenow={Math.round(chatSizes[isPortrait ? "portrait" : "landscape"])}
                  aria-valuetext={`${Math.round(chatSizes[isPortrait ? "portrait" : "landscape"])}% chat pane`}
                  tabIndex={0}
                  onPointerDown={onDividerPointerDown}
                  onPointerMove={onDividerPointerMove}
                  onPointerUp={onDividerPointerUp}
                  onPointerCancel={onDividerPointerUp}
                  onKeyDown={onDividerKeyDown}
                />
              )}
              <section
                className="chat-panel"
                aria-label="Chat"
                style={
                  whiteboardOpen
                    ? { flex: `0 0 ${chatSizes[isPortrait ? "portrait" : "landscape"]}%` }
                    : undefined
                }
              >
                <Thread />
              </section>
            </div>
          </SidebarInset>
        </SidebarProvider>
      </TooltipProvider>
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

function ChatControls({ onNewChat, whiteboardOpen, onToggleWhiteboard }: { onNewChat: () => void; whiteboardOpen: boolean; onToggleWhiteboard: () => void }) {
  const { open, openMobile, isMobile } = useSidebar();

  return (
    <header className="chat-controls">
      <SidebarTrigger
        aria-label="Toggle conversation list"
        aria-expanded={isMobile ? openMobile : open}
      />
      <button className="new-chat-button" type="button" onClick={onToggleWhiteboard} aria-pressed={whiteboardOpen}>
        {whiteboardOpen ? <ArrowLeftIcon className="inline size-3.5" aria-hidden="true" /> : <PenLineIcon className="inline size-3.5" aria-hidden="true" />}
        {whiteboardOpen ? " Back to Tutor" : " Whiteboard"}
      </button>
      <button className="new-chat-button" type="button" onClick={onNewChat}>
        <span aria-hidden="true">＋</span> New chat
      </button>
    </header>
  );
}

function useSavedRuntimeAdapters() {
  const aui = useAui();
  const history = useMemo(
    () => new SavedThreadHistoryAdapter(
      () => aui.threadListItem.getState().remoteId,
      async () => (await aui.threadListItem.initialize()).remoteId,
    ),
    [aui],
  );

  return { history };
}
