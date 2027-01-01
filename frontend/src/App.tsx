import { GhostIcon, PencilIcon, PlusIcon } from "lucide-react";
import { TooltipIconButton } from "@/components/assistant-ui/elements/tooltip-icon-button";
import {
  setIncognito,
  setWhiteboardOpen,
  useIncognito,
  useWhiteboardOpen,
} from "@/lib/ui-state";
import {
  Component,
  useEffect,
  useMemo,
  useState,
  useSyncExternalStore,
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
import { WebSpeechDictationAdapter } from "@assistant-ui/react";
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

const loadWhiteboard = () => import("@/components/whiteboard/whiteboard-panel");
type BoardPanel = Awaited<ReturnType<typeof loadWhiteboard>>["default"];

export default function App() {
  const error = useSyncExternalStore(subscribeAppError, getAppError);
  const [retrying, setRetrying] = useState(false);
  const incognito = useIncognito();
  const [incognitoNonce, setIncognitoNonce] = useState(0);
  const whiteboardOpen = useWhiteboardOpen();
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
          const messages = aui.thread().getState().messages;
          const initializePromise = aui.threadListItem.initialize();
          await ensureGuest();
          const { remoteId } = await initializePromise;
          const reverseIndex = [...messages].reverse().findIndex((message) => message.role === "user");
          const userIndex = reverseIndex < 0 ? -1 : messages.length - reverseIndex - 1;
          const user = messages[userIndex];
          const historyUser =
            user?.role !== "user"
              ? undefined
              : {
                  parentId: user.parentId,
                  message: {
                    id: user.id,
                    role: user.role,
                    content: user.content,
                    createdAt: user.createdAt,
                    attachments: user.attachments,
                    metadata: user.metadata,
                  },
                };
          return { thread_id: remoteId, history_user: historyUser };
        },
        adapters: {
          attachments: attachmentAdapter,
          dictation: new WebSpeechDictationAdapter(),
        },
        onResponse: async (response) => {
          if (response.status === 401) resetGuest();
          await recordChatResponse(response);
        },
      });
    },
  });

  const startNewChat = () => {
    if (incognito) setIncognito(false);
    clearAppError("new-chat");
    try { runtime.thread.composer.stopDictation(); } catch { /* no active dictation */ }
    void (async () => {
      try {
        await runtime.threads.switchToNewThread();
      } catch {
        reportAppError("new-chat");
      }
    })();
  };

  const enterIncognito = () => {
    setIncognito(true);
    setIncognitoNonce((n) => n + 1);
  };

  return (
    <AssistantRuntimeProvider runtime={runtime} config={config}>
      <TooltipProvider>
        <SidebarProvider defaultOpen={false} className="app-shell">
          <ThreadListSidebar />
          <SidebarInset className="app-main">
            <ChatControls onNewChat={startNewChat} onIncognito={enterIncognito} />
            {incognito && (
              <div className="incognito-banner" role="status">
                <p>Incognito: not saved to your chat history.</p>
                <button type="button" onClick={() => setIncognito(false)}>Exit incognito</button>
              </div>
            )}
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
            <div className="workspace">
              <WhiteboardHost open={whiteboardOpen} hidden={incognito} />
              {incognito ? (
                <IncognitoView key={incognitoNonce} />
              ) : (
                !whiteboardOpen && <section className="chat-panel" aria-label="Chat"><Thread /></section>
              )}
            </div>
          </SidebarInset>
        </SidebarProvider>
      </TooltipProvider>
    </AssistantRuntimeProvider>
  );
}

function IncognitoView() {
  const [draftKey] = useState(() => `incognito-${crypto.randomUUID()}`);
  const whiteboardOpen = useWhiteboardOpen();
  const runtime = useDataStreamRuntime({
    api: "/api/chat",
    protocol: "data-stream",
    sendExtraMessageFields: true,
    body: async () => {
      await ensureGuest();
      return { threadId: undefined, incognito: true };
    },
    adapters: {
      attachments: attachmentAdapter,
      dictation: new WebSpeechDictationAdapter(),
    },
    onResponse: async (response) => {
      if (response.status === 401) resetGuest();
      await recordChatResponse(response);
    },
  });
  return (
    <AssistantRuntimeProvider runtime={runtime} config={useMemo(() => AuiConfig({ tools: Tools({ toolkit: backendToolToolkit }) }), [])}>
      {whiteboardOpen ? (
        <IncognitoWhiteboard draftKey={draftKey} />
      ) : (
        <section className="chat-panel" aria-label="Chat"><Thread /></section>
      )}
    </AssistantRuntimeProvider>
  );
}

function IncognitoWhiteboard({ draftKey }: { draftKey: string }) {
  const threadId = useAuiState((state) => state.threads.mainThreadId);
  const [board, setBoard] = useState<{ Panel: BoardPanel } | "error" | undefined>(undefined);
  useEffect(() => {
    let active = true;
    void loadWhiteboard().then(
      (module) => { if (active) setBoard({ Panel: module.default }); },
      () => { if (active) setBoard("error"); },
    );
    return () => { active = false; };
  }, []);
  if (!board || !threadId) return <div className="whiteboard-panel whiteboard-loading" role="status">Loading whiteboard…</div>;
  if (board === "error") return <div className="whiteboard-panel whiteboard-loading" role="status"><ErrorState title="Could not open the whiteboard." detail="Try opening it again." onRetry={() => setBoard(undefined)} /></div>;
  return (
    <div className="board-slot">
      <WhiteboardErrorBoundary>
        <board.Panel open threadId={threadId} persistenceKey={undefined} draftKey={draftKey}>
          <Thread board />
        </board.Panel>
      </WhiteboardErrorBoundary>
    </div>
  );
}

function ChatControls({ onNewChat, onIncognito }: { onNewChat: () => void; onIncognito: () => void }) {
  const { open, openMobile, isMobile } = useSidebar();
  const whiteboardOpen = useWhiteboardOpen();
  return (
    <header className="chat-controls">
      <SidebarTrigger
        aria-label="Toggle conversation list"
        aria-expanded={isMobile ? openMobile : open}
      />
      <span className="chat-controls-spacer" />
      <div className="chat-controls-actions">
        <button
          type="button"
          className="header-whiteboard-button"
          aria-pressed={whiteboardOpen}
          onClick={() => setWhiteboardOpen(!whiteboardOpen)}
        >
          <PencilIcon aria-hidden="true" className="size-4" /> Whiteboard mode
        </button>
        <TooltipIconButton tooltip="Incognito" aria-label="Incognito" onClick={onIncognito}>
          <GhostIcon aria-hidden="true" className="size-4" />
        </TooltipIconButton>
        {!open && (
          <button className="new-chat-button" type="button" onClick={onNewChat}>
            <PlusIcon aria-hidden="true" className="size-4" /> New chat
          </button>
        )}
      </div>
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

function WhiteboardHost({ open, hidden }: { open: boolean; hidden: boolean }) {
  const threadId = useAuiState((state) => state.threads.mainThreadId);
  const [recent, setRecent] = useState<string[]>([]);
  const previous = recent.find((id) => id !== threadId);
  const keepPrevious = useAuiState((state) => open && !!previous && state.threads.threadIds.includes(previous));
  useEffect(() => {
    setRecent(keepPrevious && previous ? [threadId, previous] : [threadId]);
  }, [threadId, keepPrevious, previous]);
  const boards = keepPrevious && previous ? [threadId, previous] : [threadId];
  return boards.map((id) => <ConversationBoard key={id} open={!hidden && open && id === threadId} threadId={id} />);
}

function ConversationBoard({ open, threadId }: { open: boolean; threadId: string }) {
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
      <board.Panel open={open} threadId={threadId} persistenceKey={`tutor-whiteboard-${board.remoteId}`}>
        <Thread board />
      </board.Panel>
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
