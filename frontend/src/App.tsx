import { GhostIcon, PlusIcon } from "lucide-react";
import { TooltipIconButton } from "@/components/assistant-ui/elements/tooltip-icon-button";
import {
  isIncognitoId,
  markIncognito,
  unmarkIncognito,
  useIncognitoVersion,
  useWhiteboardOpen,
} from "@/lib/ui-state";
import {
  Component,
  useEffect,
  useMemo,
  useRef,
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

// tldraw is large, so it loads only when the learner opens the whiteboard.
const loadWhiteboard = () => import("@/components/whiteboard/whiteboard-panel");
type BoardPanel = Awaited<ReturnType<typeof loadWhiteboard>>["default"];

export default function App() {
  const error = useSyncExternalStore(subscribeAppError, getAppError);
  const [retrying, setRetrying] = useState(false);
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
          // Chat needs the signed guest credential from /api/session (#78).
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
          if (isIncognitoId(remoteId)) return { incognito: true, history_user: historyUser };
          return { thread_id: remoteId, history_user: historyUser };
        },
        adapters: {
          attachments: attachmentAdapter,
          dictation: new WebSpeechDictationAdapter(),
        },
        onResponse: async (response) => {
          // A missing or expired credential: renew it before the guest presses Retry.
          if (response.status === 401) resetGuest();
          await recordChatResponse(response);
        },
        // Chat failures (including 429 limits) are shown in the message's error popup, not here.
      });
    },
  });

  const startNewChat = () => {
    clearAppError("new-chat");
    try { runtime.thread.composer.stopDictation(); } catch { /* no active dictation */ }
    const previousId = runtime.threads.getState().mainThreadId;
    const wasIncognito = !!previousId && isIncognitoId(previousId);
    if (wasIncognito) {
      try { runtime.thread.cancelRun(); } catch { /* no active run */ }
    }
    void (async () => {
      try {
        await runtime.threads.switchToNewThread();
        if (wasIncognito && previousId) {
          const currentId = runtime.threads.getState().mainThreadId;
          if (currentId !== previousId) {
            await runtime.threads.getItemById(previousId).delete().catch(() => {});
          } else {
            unmarkIncognito(previousId);
          }
        }
      } catch {
        reportAppError("new-chat");
      }
    })();
  };

  const startIncognitoChat = () => {
    clearAppError("new-chat");
    try { runtime.thread.composer.stopDictation(); } catch { /* no active dictation */ }
    const previousId = runtime.threads.getState().mainThreadId;
    if (previousId && isIncognitoId(previousId)) {
      try { runtime.thread.cancelRun(); } catch { /* no active run */ }
    }
    void (async () => {
      try {
        await runtime.threads.switchToNewThread();
        const id = runtime.threads.getState().mainThreadId;
        if (id) markIncognito(id);
        if (previousId && previousId !== id) {
          await runtime.threads.getItemById(previousId).delete().catch(() => {});
        }
      } catch {
        reportAppError("new-chat");
      }
    })();
  };

  return (
    <AssistantRuntimeProvider runtime={runtime} config={config}>
      <IncognitoDiscardTracker />
      <TooltipProvider>
        <SidebarProvider defaultOpen={false} className="app-shell">
          <ThreadListSidebar />
          <SidebarInset className="app-main">
            <ChatControls onNewChat={startNewChat} onIncognito={startIncognitoChat} />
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
            <IncognitoBanner onExit={startNewChat} />
            <div className="workspace">
              <WhiteboardHost open={whiteboardOpen} />
              {!whiteboardOpen && <section className="chat-panel" aria-label="Chat"><Thread /></section>}
            </div>
          </SidebarInset>
        </SidebarProvider>
      </TooltipProvider>
    </AssistantRuntimeProvider>
  );
}

function IncognitoDiscardTracker() {
  const mainThreadId = useAuiState((state) => state.threads.mainThreadId);
  const aui = useAui();
  const previous = useRef<string | undefined>(undefined);
  const initialized = useRef(false);
  useEffect(() => {
    if (!initialized.current) {
      initialized.current = true;
      previous.current = mainThreadId;
      return;
    }
    const previousId = previous.current;
    previous.current = mainThreadId;
    if (previousId && previousId !== mainThreadId && isIncognitoId(previousId)) {
      try { void aui.threads.item({ id: previousId }).delete(); } catch { /* thread already removed */ }
    }
  }, [mainThreadId, aui]);
  return null;
}

function IncognitoBanner({ onExit }: { onExit: () => void }) {
  useIncognitoVersion();
  const mainThreadId = useAuiState((state) => state.threads.mainThreadId);
  if (!isIncognitoId(mainThreadId)) return null;
  return (
    <div className="incognito-banner" role="status">
      <p>Incognito: not saved to your chat history.</p>
      <button type="button" onClick={onExit}>Exit incognito</button>
    </div>
  );
}

function ChatControls({ onNewChat, onIncognito }: { onNewChat: () => void; onIncognito: () => void }) {
  const { open, openMobile, isMobile } = useSidebar();

  return (
    <header className="chat-controls">
      <SidebarTrigger
        aria-label="Toggle conversation list"
        aria-expanded={isMobile ? openMobile : open}
      />
      <span className="chat-controls-spacer" />
      <div className="chat-controls-actions">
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

function WhiteboardHost({ open }: { open: boolean }) {
  const threadId = useAuiState((state) => state.threads.mainThreadId);
  const [recent, setRecent] = useState<string[]>([]);
  const previous = recent.find((id) => id !== threadId);
  const keepPrevious = useAuiState((state) => open && !!previous && state.threads.threadIds.includes(previous));

  useEffect(() => {
    setRecent(keepPrevious && previous ? [threadId, previous] : [threadId]);
  }, [threadId, keepPrevious, previous]);

  const boards = keepPrevious && previous ? [threadId, previous] : [threadId];
  return boards.map((id) => <ConversationBoard key={id} open={open && id === threadId} threadId={id} />);
}

function ConversationBoard({ open, threadId }: { open: boolean; threadId: string }) {
  const aui = useAui();
  useIncognitoVersion();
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
      <board.Panel open={open} threadId={threadId} persistenceKey={isIncognitoId(threadId) || isIncognitoId(board.remoteId) ? undefined : `tutor-whiteboard-${board.remoteId}`}>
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
