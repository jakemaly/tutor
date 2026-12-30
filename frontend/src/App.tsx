import {
  Component,
  lazy,
  Suspense,
  useEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from "react";
import { ArrowLeftIcon, PenLineIcon } from "lucide-react";
import {
  AuiConfig,
  AssistantRuntimeProvider,
  Tools,
  useAui,
  useAuiState,
  useRemoteThreadListRuntime,
} from "@assistant-ui/react";
import { useDataStreamRuntime } from "@assistant-ui/react-data-stream";
import { attachmentAdapter } from "@/lib/attachments";
import { Thread } from "@/components/assistant-ui/elements/thread.aui";
import { ThreadListSidebar } from "@/components/threadlist-sidebar.aui";
import {
  ensureGuest,
  resetGuest,
  SavedThreadHistoryAdapter,
  SavedThreadListAdapter,
} from "@/lib/saved-threads";
import { recordChatResponse } from "@/lib/chat-limits";
import { takeWebSearchConsent } from "@/lib/web-search-consent";
import {
  SidebarInset,
  SidebarProvider,
  SidebarTrigger,
} from "@/components/ui/sidebar";
import { useSidebar } from "@/components/ui/sidebar-context";
import { TooltipProvider } from "@/components/ui/tooltip";
import { backendToolToolkit } from "@/components/assistant-ui/backend-tool-toolkit";

const LearningPanel = lazy(() => import("@/components/learning/LearningPanel"));
const WhiteboardPanel = lazy(() => import("@/components/whiteboard/whiteboard-panel"));

type SplitAxis = "landscape" | "portrait";

const DEFAULT_CHAT_SIZES: Record<SplitAxis, number> = { landscape: 28, portrait: 30 };
const MIN_CHAT_SIZE = 20;
const MAX_CHAT_SIZE = 45;

export default function App() {
  const [error, setError] = useState<string | null>(null);
  const [whiteboardOpen, setWhiteboardOpen] = useState(false);
  const [learningOpen, setLearningOpen] = useState(false);
  const [chatSizes, setChatSizes] = useState(DEFAULT_CHAT_SIZES);
  const [isPortrait, setIsPortrait] = useState(
    () => typeof window !== "undefined" && window.matchMedia("(orientation: portrait)").matches,
  );
  const workspaceRef = useRef<HTMLDivElement>(null);
  const dividerDrag = useRef<{ pointerId: number; axis: SplitAxis } | null>(null);
  const config = useMemo(
    () => AuiConfig({ tools: Tools({ toolkit: backendToolToolkit }) }),
    [],
  );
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
        sendExtraMessageFields: true,
        body: async () => {
          const consentThread = aui.threadListItem.getState().id;
          // Chat needs the signed guest credential from /api/session (#78).
          await ensureGuest();
          const messages = aui.thread().getState().messages;
          const reverseIndex = [...messages].reverse().findIndex((message) => message.role === "user");
          const userIndex = reverseIndex < 0 ? -1 : messages.length - reverseIndex - 1;
          const user = messages[userIndex];
          const remoteId = (await aui.threadListItem.initialize()).remoteId;
          return {
            thread_id: remoteId,
            web_search: await takeWebSearchConsent(consentThread, user?.role === "user" ? user : undefined, remoteId),
            history_user: user?.role !== "user" ? undefined : {
              parentId: user.parentId,
              message: {
                id: user.id,
                role: user.role,
                content: user.content,
                createdAt: user.createdAt,
                attachments: user.attachments,
                metadata: user.metadata,
              },
            },
          };
        },
        adapters: { attachments: attachmentAdapter },
        onResponse: async (response) => {
          if (response.ok) setError(null);
          // A missing or expired credential: renew it before the guest presses Retry.
          if (response.status === 401) resetGuest();
          await recordChatResponse(response);
        },
        // Chat failures (including 429 limits) are shown in the message's error popup, not here.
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
    if (!whiteboardOpen) setLearningOpen(false);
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
    <AssistantRuntimeProvider runtime={runtime} config={config}>
      <TooltipProvider>
        <SidebarProvider defaultOpen={false} className="app-shell">
          <ThreadListSidebar />
          <SidebarInset className="app-main">
            <ChatControls
              onNewChat={startNewChat}
              whiteboardOpen={whiteboardOpen}
              onToggleWhiteboard={toggleWhiteboard}
              learningOpen={learningOpen}
              onToggleLearning={() => {
                setWhiteboardOpen(false);
                setLearningOpen((open) => !open);
              }}
            />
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
              style={learningOpen && isPortrait ? { flexDirection: "column" } : undefined}
            >
              {learningOpen && (
                <Suspense fallback={<div role="status">Loading practice…</div>}>
                  <LearningPanel />
                </Suspense>
              )}
              {whiteboardOpen && (
                <WhiteboardHost />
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
                    : learningOpen ? { flex: "1 1 45%", minWidth: 0 } : undefined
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

function ChatControls({ onNewChat, whiteboardOpen, onToggleWhiteboard, learningOpen, onToggleLearning }: { onNewChat: () => void; whiteboardOpen: boolean; onToggleWhiteboard: () => void; learningOpen: boolean; onToggleLearning: () => void }) {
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
      <button className="new-chat-button" type="button" onClick={onToggleLearning} aria-pressed={learningOpen}>My learning</button>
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

function WhiteboardHost() {
  const aui = useAui();
  const threadId = useAuiState((state) => state.threads.mainThreadId);
  const [attempt, setAttempt] = useState(0);
  const [board, setBoard] = useState<{ threadId: string; remoteId?: string; error?: boolean }>();

  useEffect(() => {
    let active = true;
    void aui.threads.item({ id: threadId }).initialize().then(
      ({ remoteId }) => { if (active) setBoard({ threadId, remoteId }); },
      () => { if (active) setBoard({ threadId, error: true }); },
    );
    return () => { active = false; };
  }, [aui, threadId, attempt]);

  if (board?.threadId === threadId && board.error) {
    return <div className="whiteboard-panel whiteboard-loading" role="alert">
      <p>Could not open the whiteboard.</p>
      <button type="button" onClick={() => { setBoard(undefined); setAttempt((value) => value + 1); }}>Try again</button>
    </div>;
  }
  if (board?.threadId !== threadId || !board.remoteId) {
    return <div className="whiteboard-panel whiteboard-loading" role="status">Loading whiteboard…</div>;
  }
  return <WhiteboardErrorBoundary key={`${threadId}-${attempt}`}>
    <Suspense fallback={<div className="whiteboard-panel whiteboard-loading" role="status">Loading whiteboard…</div>}>
      <WhiteboardPanel key={threadId} threadId={threadId} persistenceKey={`tutor-whiteboard-${board.remoteId}`} />
    </Suspense>
  </WhiteboardErrorBoundary>;
}

class WhiteboardErrorBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() {
    if (this.state.failed) return <div className="whiteboard-panel whiteboard-loading" role="alert">
      <p>Could not open the whiteboard.</p>
      <button type="button" onClick={() => window.location.reload()}>Reload page</button>
    </div>;
    return this.props.children;
  }
}
