import { GhostIcon, PencilIcon, PlusIcon } from "lucide-react";
import { TooltipIconButton } from "@/components/assistant-ui/elements/tooltip-icon-button";
import { leaveChat, setIncognito, useIncognito } from "@/lib/ui-state";
import {
  useEffect,
  useMemo,
  useState,
  useSyncExternalStore,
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
import { TutorDictationAdapter } from "@/lib/dictation";
import { ErrorBoundary, ErrorState } from "@/components/error-state";
import { clearAppError, reportAppError, useAppError } from "@/lib/app-error";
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

const auiConfig = AuiConfig({ tools: Tools({ toolkit: backendToolToolkit }) });

const useChatRuntime = (body: () => Promise<Record<string, unknown>>) =>
  useDataStreamRuntime({
    api: "/api/chat",
    protocol: "data-stream",
    sendExtraMessageFields: true,
    body,
    adapters: {
      attachments: attachmentAdapter,
      dictation: new TutorDictationAdapter(),
    },
    onResponse: async (response) => {
      if (response.status === 401) resetGuest();
      await recordChatResponse(response);
    },
  });

const adapter = Object.assign(new SavedThreadListAdapter(), { unstable_useAdapters: useSavedRuntimeAdapters });

export default function App() {
  const appError = useAppError();
  const [retrying, setRetrying] = useState(false);
  const incognito = useIncognito();
  const [incognitoNonce, setIncognitoNonce] = useState(0);
  const [whiteboardOpen, setWhiteboardOpen] = useState(false);
  const runtime = useRemoteThreadListRuntime({
    adapter,
    runtimeHook: function useTutorRuntime() {
      const aui = useAui();
      return useChatRuntime(async () => {
        const messages = aui.thread().getState().messages;
        const initializePromise = aui.threadListItem.initialize();
        await ensureGuest();
        const { remoteId } = await initializePromise;
        const user = [...messages].reverse().find((message) => message.role === "user");
        return {
          thread_id: remoteId,
          history_user: user && {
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
      });
    },
  });

  const listFailed = useSyncExternalStore(
    runtime.threads.subscribe,
    () => Boolean(runtime.threads.getState().loadError),
  );
  // Another action can replace the saved-chats error while the list is still missing.
  const error = appError ?? (listFailed ? "list" : null);

  const startNewChat = () => {
    leaveChat(() => runtime.thread.composer.stopDictation());
    clearAppError("new-chat");
    void runtime.threads.switchToNewThread().catch(() => reportAppError("new-chat"));
  };

  const enterIncognito = () => {
    setIncognito(true);
    setIncognitoNonce((n) => n + 1);
  };

  return (
    <AssistantRuntimeProvider runtime={runtime} config={auiConfig}>
      <TooltipProvider>
        <SidebarProvider defaultOpen={false} className="app-shell">
          <ThreadListSidebar />
          <SidebarInset className="app-main">
            <ChatControls
              whiteboardOpen={whiteboardOpen}
              onWhiteboard={() => setWhiteboardOpen(!whiteboardOpen)}
              onIncognito={enterIncognito}
              onNewChat={startNewChat}
            />
            {incognito && (
              <div className="incognito-banner" role="status">
                <p>Incognito: not saved to your chat history.</p>
                <button type="button" onClick={() => setIncognito(false)}>Exit incognito</button>
              </div>
            )}
            {error && (
              <ErrorState
                className="app-error"
                title={error === "microphone" ? "Could not start voice input." : error === "session" ? "Could not start your session." : error === "new-chat" ? "Could not start a new chat." : "Could not access saved chats."}
                detail={error === "microphone" ? "Allow microphone access in your browser, then try again." : error === "session" ? "Retry, then send your message again." : error === "storage" ? "Try the action again." : "Please try again."}
                actionLabel={error === "storage" || error === "microphone" ? "Dismiss" : "Retry"}
                retrying={retrying}
                onRetry={() => {
                  if (error === "new-chat") { startNewChat(); return; }
                  if (error === "storage" || error === "microphone") { clearAppError(error); return; }
                  setRetrying(true);
                  void ensureGuest().then(async () => {
                    if (error === "list" || runtime.threads.getState().loadError) await runtime.threads.reload();
                  }).catch(() => {}).finally(() => setRetrying(false));
                }}
              />
            )}
            <div className="workspace">
              <WhiteboardHost open={whiteboardOpen && !incognito} />
              {incognito ? (
                <IncognitoView key={incognitoNonce} whiteboardOpen={whiteboardOpen} />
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

function IncognitoView({ whiteboardOpen }: { whiteboardOpen: boolean }) {
  const [draftKey] = useState(() => `incognito-${crypto.randomUUID()}`);
  const runtime = useChatRuntime(async () => {
    await ensureGuest();
    return { threadId: undefined, incognito: true };
  });
  return (
    <AssistantRuntimeProvider runtime={runtime} config={auiConfig}>
      <IncognitoBoard open={whiteboardOpen} draftKey={draftKey} />
      {!whiteboardOpen && <section className="chat-panel" aria-label="Chat"><Thread /></section>}
    </AssistantRuntimeProvider>
  );
}

function IncognitoBoard({ open, draftKey }: { open: boolean; draftKey: string }) {
  const threadId = useAuiState((state) => state.threads.mainThreadId);
  return <ConversationBoard open={open} threadId={threadId} incognitoDraftKey={draftKey} />;
}

function ChatControls({ whiteboardOpen, onWhiteboard, onIncognito, onNewChat }: {
  whiteboardOpen: boolean;
  onWhiteboard: () => void;
  onIncognito: () => void;
  onNewChat: () => void;
}) {
  const { open, openMobile, isMobile } = useSidebar();
  return (
    <header className="chat-controls">
      <SidebarTrigger
        aria-label="Toggle conversation list"
        aria-expanded={isMobile ? openMobile : open}
      />
      <div className="chat-controls-actions">
        <button
          type="button"
          className="header-whiteboard-button"
          aria-pressed={whiteboardOpen}
          onClick={onWhiteboard}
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

function WhiteboardHost({ open }: { open: boolean }) {
  const threadId = useAuiState((state) => state.threads.mainThreadId);
  const threadIds = useAuiState((state) => state.threads.threadIds);
  const [recent, setRecent] = useState<string[]>([]);
  const previous = open ? recent.find((id) => id !== threadId && threadIds.includes(id)) : undefined;
  const boards = previous ? [threadId, previous] : [threadId];
  useEffect(() => setRecent(previous ? [threadId, previous] : [threadId]), [threadId, previous]);
  return boards.map((id) => <ConversationBoard key={id} open={open && id === threadId} threadId={id} />);
}

function ConversationBoard({ open, threadId, incognitoDraftKey }: { open: boolean; threadId: string; incognitoDraftKey?: string }) {
  const aui = useAui();
  const [board, setBoard] = useState<{ persistenceKey?: string; Panel: BoardPanel } | "error">();
  useEffect(() => {
    if (!open || board) return;
    let active = true;
    const saved = incognitoDraftKey ? undefined : aui.threads.item({ id: threadId }).initialize();
    void Promise.all([loadWhiteboard(), saved]).then(
      ([module, thread]) => { if (active) setBoard({ persistenceKey: thread && `tutor-whiteboard-${thread.remoteId}`, Panel: module.default }); },
      () => { if (active) setBoard("error"); },
    );
    return () => { active = false; };
  }, [aui, threadId, incognitoDraftKey, open, board]);
  if (!board || board === "error") {
    if (!open) return null;
    return <div className="whiteboard-panel whiteboard-loading" role="status">
      {board === "error"
        ? <ErrorState title="Could not open the whiteboard." detail="Try opening it again." onRetry={() => setBoard(undefined)} />
        : "Loading whiteboard…"}
    </div>;
  }
  return <div className="board-slot" hidden={!open} inert={!open}>
    <ErrorBoundary fallback={boardCrashed}>
      <board.Panel open={open} threadId={threadId} persistenceKey={board.persistenceKey} draftKey={incognitoDraftKey}>
        <Thread board />
      </board.Panel>
    </ErrorBoundary>
  </div>;
}

const boardCrashed = <div className="whiteboard-panel whiteboard-loading">
  <ErrorState title="Could not open the whiteboard." detail="Reload the page to try again." actionLabel="Reload page" onRetry={() => window.location.reload()} />
</div>;
