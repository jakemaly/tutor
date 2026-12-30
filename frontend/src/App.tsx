import { PlusIcon, XIcon } from "lucide-react";
import {
  Component,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from "react";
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
import { ErrorState } from "@/components/error-state";
import { clearAppError, getAppError, reportAppError, subscribeAppError } from "@/lib/app-error";
import { Thread } from "@/components/assistant-ui/elements/thread.aui";
import { ThreadListSidebar } from "@/components/threadlist-sidebar.aui";
import {
  ensureGuest,
  resetGuest,
  SavedThreadHistoryAdapter,
  SavedThreadListAdapter,
} from "@/lib/saved-threads";
import { recordChatResponse } from "@/lib/chat-limits";
import {
  SidebarInset,
  SidebarProvider,
  SidebarTrigger,
} from "@/components/ui/sidebar";
import { useSidebar } from "@/components/ui/sidebar-context";
import { TooltipProvider } from "@/components/ui/tooltip";
import { backendToolToolkit } from "@/components/assistant-ui/backend-tool-toolkit";

// tldraw is large, so it loads only when the learner opens the whiteboard.
const loadWhiteboard = () => import("@/components/whiteboard/whiteboard-panel");
type BoardPanel = Awaited<ReturnType<typeof loadWhiteboard>>["default"];

type SplitAxis = "landscape" | "portrait";

const DEFAULT_CHAT_SIZES: Record<SplitAxis, number> = { landscape: 32, portrait: 43 };
const MIN_CHAT_SIZE = 20;
const MAX_CHAT_SIZE = 45;

export default function App() {
  const error = useSyncExternalStore(subscribeAppError, getAppError);
  const [retrying, setRetrying] = useState(false);
  const [whiteboardOpen, setWhiteboardOpen] = useState(false);
  const [boardChatOpen, setBoardChatOpen] = useState(false);
  const split = whiteboardOpen && boardChatOpen;
  const [chatSizes, setChatSizes] = useState(DEFAULT_CHAT_SIZES);
  const [isPortrait, setIsPortrait] = useState(
    () => typeof window !== "undefined" && window.matchMedia("(orientation: portrait)").matches,
  );
  const workspaceRef = useRef<HTMLDivElement>(null);
  const chatPanel = useRef<HTMLElement>(null);
  const dividerDrag = useRef<{ pointerId: number; axis: SplitAxis; bounds: DOMRect; size: number } | null>(null);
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
          // Chat needs the signed guest credential from /api/session (#78).
          await ensureGuest();
          const messages = aui.thread().getState().messages;
          const reverseIndex = [...messages].reverse().findIndex((message) => message.role === "user");
          const userIndex = reverseIndex < 0 ? -1 : messages.length - reverseIndex - 1;
          const user = messages[userIndex];
          return {
            thread_id: (await aui.threadListItem.initialize()).remoteId,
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

  const threadId = useSyncExternalStore(runtime.threads.subscribe, () => runtime.threads.getState().mainThreadId);
  useEffect(() => {
    setBoardChatOpen(false);
    dividerDrag.current = null;
  }, [threadId]);

  const selectWorkspace = (open: boolean) => {
    if (open && !whiteboardOpen) {
      setChatSizes(DEFAULT_CHAT_SIZES);
    }
    if (!open) {
      dividerDrag.current = null;
      setBoardChatOpen(false);
    }
    setWhiteboardOpen(open);
  };

  const resizeChat = (axis: SplitAxis, size: number) => {
    setChatSizes((current) => ({
      ...current,
      [axis]: Math.max(MIN_CHAT_SIZE, Math.min(MAX_CHAT_SIZE, size)),
    }));
  };

  const onDividerPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (!workspaceRef.current || dividerDrag.current) return;
    const axis = isPortrait ? "portrait" : "landscape";
    const bounds = workspaceRef.current.getBoundingClientRect();
    dividerDrag.current = { pointerId: event.pointerId, axis, bounds, size: chatSizes[axis] };
    event.currentTarget.setPointerCapture(event.pointerId);
  };

  const onDividerPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dividerDrag.current;
    if (!drag || drag.pointerId !== event.pointerId || !chatPanel.current) return;
    const { bounds } = drag;

    const total = drag.axis === "portrait" ? bounds.height : bounds.width;
    if (!total) return;
    const size =
      drag.axis === "portrait" ? event.clientY - bounds.top : bounds.right - event.clientX;
    drag.size = Math.max(MIN_CHAT_SIZE, Math.min(MAX_CHAT_SIZE, (size / total) * 100));
    chatPanel.current.style.flexBasis = `${drag.size}%`;
    const percent = Math.round(drag.size);
    event.currentTarget.setAttribute("aria-valuenow", String(percent));
    event.currentTarget.setAttribute("aria-valuetext", `${percent}% chat pane`);
  };

  const onDividerPointerUp = (event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dividerDrag.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    dividerDrag.current = null;
    resizeChat(drag.axis, drag.size);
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
    clearAppError("new-chat");
    void runtime.threads.switchToNewThread().catch(() => reportAppError("new-chat"));
  };

  return (
    <AssistantRuntimeProvider runtime={runtime} config={config}>
      <TooltipProvider>
        <SidebarProvider defaultOpen={false} className="app-shell">
          <ThreadListSidebar />
          <SidebarInset className="app-main">
            <ChatControls onNewChat={startNewChat} whiteboardOpen={whiteboardOpen} onSelectWorkspace={selectWorkspace} />
            {error && (
              <ErrorState
                className="app-error"
                title={error === "session" ? "Could not start your session." : error === "new-chat" ? "Could not start a new chat." : "Could not access saved chats."}
                detail={error === "session" ? "Retry, then send your message again." : error === "storage" ? "Try the action again." : "Please try again."}
                actionLabel={error === "storage" ? "Dismiss" : "Retry"}
                retrying={retrying}
                onRetry={() => {
                  if (error === "new-chat") { startNewChat(); return; }
                  if (error === "storage") { clearAppError("storage"); return; }
                  setRetrying(true);
                  void ensureGuest().then(async () => {
                    if (error === "list" || runtime.threads.getState().loadError) await runtime.threads.reload();
                  }).catch(() => {}).finally(() => setRetrying(false));
                }}
              />
            )}
            <div
              ref={workspaceRef}
              className={`workspace-split${whiteboardOpen ? " has-whiteboard" : ""}`}
            >
              <WhiteboardHost split={split} open={whiteboardOpen} onSent={() => setBoardChatOpen(true)} />
              {split && (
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
                  onLostPointerCapture={onDividerPointerUp}
                  onKeyDown={onDividerKeyDown}
                />
              )}
              <section
                ref={chatPanel}
                className="chat-panel"
                hidden={whiteboardOpen && !split}
                aria-label="Chat"
                style={
                  split
                    ? { flex: `0 0 ${chatSizes[isPortrait ? "portrait" : "landscape"]}%` }
                    : undefined
                }
              >
                {split && (
                  <button className="board-chat-toggle" type="button" aria-label="Hide chat" onClick={() => setBoardChatOpen(false)}>
                    <XIcon size={18} />
                  </button>
                )}
                <Thread />
              </section>
            </div>
          </SidebarInset>
        </SidebarProvider>
      </TooltipProvider>
    </AssistantRuntimeProvider>
  );
}

function ChatControls({ onNewChat, whiteboardOpen, onSelectWorkspace }: { onNewChat: () => void; whiteboardOpen: boolean; onSelectWorkspace: (open: boolean) => void }) {
  const { open, openMobile, isMobile } = useSidebar();

  return (
    <header className="chat-controls">
      <SidebarTrigger
        aria-label="Toggle conversation list"
        aria-expanded={isMobile ? openMobile : open}
      />
      <div className="workspace-control" role="group" aria-label="Workspace">
        <button type="button" aria-pressed={!whiteboardOpen} onClick={() => onSelectWorkspace(false)}>Chat</button>
        <button type="button" aria-pressed={whiteboardOpen} onClick={() => onSelectWorkspace(true)}>Whiteboard</button>
      </div>
      <button className="new-chat-button" type="button" onClick={onNewChat}>
        <PlusIcon aria-hidden="true" className="size-4" /> New chat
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

type BoardWorkspace = { open: boolean; split: boolean; onSent: () => void };

function WhiteboardHost({ open, split, onSent }: BoardWorkspace) {
  const threadId = useAuiState((state) => state.threads.mainThreadId);
  const [recent, setRecent] = useState<string[]>([]);
  const previous = recent.find((id) => id !== threadId);
  const keepPrevious = useAuiState((state) => open && !!previous && state.threads.threadIds.includes(previous));

  useEffect(() => {
    setRecent(keepPrevious && previous ? [threadId, previous] : [threadId]);
  }, [threadId, keepPrevious, previous]);

  const boards = keepPrevious && previous ? [threadId, previous] : [threadId];
  return boards.map((id) => <ConversationBoard split={split && id === threadId} onSent={onSent} key={id} open={open && id === threadId} threadId={id} />);
}

function ConversationBoard({ open, split, threadId, onSent }: BoardWorkspace & { threadId: string }) {
  const aui = useAui();
  const [board, setBoard] = useState<{ remoteId: string; Panel: BoardPanel } | "error">();

  useEffect(() => {
    if (!open || board) return;
    let active = true;
    void Promise.all([loadWhiteboard(), aui.threads.item({ id: threadId }).initialize()]).then(
      ([module, { remoteId }]) => { if (active) setBoard({ remoteId, Panel: module.default }); },
      () => { if (active) setBoard("error"); },
    );
    return () => { active = false; };
  }, [aui, threadId, open, board]);

  if (!board || board === "error") {
    if (!open) return null;
    return <div className="whiteboard-panel whiteboard-loading" role="status">
      {board === "error"
        ? <ErrorState title="Could not open the whiteboard." detail="Try opening it again." onRetry={() => setBoard(undefined)} />
        : "Loading whiteboard…"}
    </div>;
  }
  return <div className="board-slot" hidden={!open} inert={!open}>
    <WhiteboardErrorBoundary>
      <board.Panel split={split} onSent={onSent} open={open} threadId={threadId} persistenceKey={`tutor-whiteboard-${board.remoteId}`} />
    </WhiteboardErrorBoundary>
  </div>;
}

class WhiteboardErrorBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() {
    if (this.state.failed) return <div className="whiteboard-panel whiteboard-loading">
      <ErrorState title="Could not open the whiteboard." detail="Reload the page to try again." retrying={false} actionLabel="Reload page" onRetry={() => window.location.reload()} />
    </div>;
    return this.props.children;
  }
}
