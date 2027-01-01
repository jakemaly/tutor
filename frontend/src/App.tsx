import { PlusIcon } from "lucide-react";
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

// tldraw is large, so it loads only when the learner opens the whiteboard.
const loadWhiteboard = () => import("@/components/whiteboard/whiteboard-panel");
type BoardPanel = Awaited<ReturnType<typeof loadWhiteboard>>["default"];

export default function App() {
  const appError = useAppError();
  const [retrying, setRetrying] = useState(false);
  const [whiteboardOpen, setWhiteboardOpen] = useState(false);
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
          const user = [...messages].reverse().find((message) => message.role === "user");
          return {
            thread_id: (await aui.threadListItem.initialize()).remoteId,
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

  const listFailed = useSyncExternalStore(
    runtime.threads.subscribe,
    () => Boolean(runtime.threads.getState().loadError),
  );
  // Another action can replace the saved-chats error while the list is still missing.
  const error = appError ?? (listFailed ? "list" : null);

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
            <ChatControls onNewChat={startNewChat} whiteboardOpen={whiteboardOpen} onSelectWorkspace={setWhiteboardOpen} />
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
              <WhiteboardHost open={whiteboardOpen} />
              {!whiteboardOpen && <section className="chat-panel" aria-label="Chat"><Thread /></section>}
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
      {!open && (
        <button className="new-chat-button" type="button" onClick={onNewChat}>
          <PlusIcon aria-hidden="true" className="size-4" /> New chat
        </button>
      )}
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
    <ErrorBoundary fallback={boardCrashed}>
      <board.Panel open={open} threadId={threadId} persistenceKey={`tutor-whiteboard-${board.remoteId}`}>
        <Thread board />
      </board.Panel>
    </ErrorBoundary>
  </div>;
}

const boardCrashed = <div className="whiteboard-panel whiteboard-loading">
  <ErrorState title="Could not open the whiteboard." detail="Reload the page to try again." actionLabel="Reload page" onRetry={() => window.location.reload()} />
</div>;
