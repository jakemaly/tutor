import { groupAdjacentTools } from "./group-activity";
import { ActivityGroup, AssistantWaiting, SkillToolStatus, WebSearchToolStatus } from "./activity";
import { FollowupSuggestions } from "./followup-suggestions";
import { createDeferredMarkdown } from "./deferred-markdown";
import { TooltipIconButton } from "@/components/assistant-ui/elements/tooltip-icon-button";
import {
  MessageDaySeparator,
  MessageTimestamp,
} from "@/components/day-separator";
import { Button } from "@/components/ui/button";
import { ErrorState } from "@/components/error-state";
import { ImagePreview } from "./image-preview";
import type { ImageMessagePartProps } from "@assistant-ui/react";
import { cn } from "@/lib/utils";
import { describeChatError, formatReset } from "@/lib/chat-error";
import {
  clearConcurrentLimit,
  recordChatError,
  setChatLimit,
  useChatLimit,
  useDailyLimitReached,
} from "@/lib/chat-limits";
import attachmentIcon from "@/assets/attachment.svg";
import {
  ActionBarMorePrimitive,
  ActionBarPrimitive,
  AuiIf,
  AttachmentPrimitive,
  type AssistantState,
  BranchPickerPrimitive,
  ComposerPrimitive,
  MessagePrimitive,
  ThreadPrimitive,
  useAuiEvent,
  useAui,
  useAuiState,
} from "@assistant-ui/react";
import {
  ArrowDownIcon,
  ArrowUpIcon,
  CheckIcon,
  ChevronLeftIcon,
  ChevronRightIcon,
  CopyIcon,
  DownloadIcon,
  MicIcon,
  MoreHorizontalIcon,
  PencilIcon,
  FileTextIcon,
  RefreshCwIcon,
  SquareIcon,
  XIcon,
} from "lucide-react";
import { useWhiteboardOpen, setWhiteboardOpen } from "@/lib/ui-state";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type FC,
  type KeyboardEvent,
  type MouseEvent,
  type Ref,
} from "react";

const loadMarkdown = () => import("./markdown-text").then(({ MarkdownText }) => ({ default: MarkdownText }));
const DeferredMarkdown = createDeferredMarkdown(loadMarkdown);

const isNewChatView = (s: AssistantState) =>
  s.thread.messages.length === 0 &&
  (!s.thread.isLoading || s.threads.isLoading);

// A switched thread that is still fetching its history: skeleton, not welcome.
const isHistoryLoadingView = (s: AssistantState) =>
  s.thread.messages.length === 0 &&
  s.thread.isLoading &&
  !s.thread.isDisabled &&
  !s.threads.isLoading;

// Long enough for a send to show up as a pending submission or a running reply.
const SEND_GUARD_FALLBACK_MS = 1500;
// Stop takes Send's place; the second click of a double-click must not land on it.
const STOP_GRACE_MS = 500;

interface SendGuard {
  /** True for the first click/Enter of a send; false for repeats while it is pending. */
  claim: () => boolean;
  /** True just after a send, when a Stop click is the tail of a double-click. */
  justSent: () => boolean;
}

/**
 * One request per click or Enter: repeats are ignored until the reply (or the pending
 * submission) ends, and Stop returns `busy` to false so the composer is usable again.
 */
function useSendGuard(busySelector: (s: AssistantState) => boolean): SendGuard {
  const busy = useAuiState(busySelector);
  const busyRef = useRef(busy);
  const pending = useRef(false);
  const claimedAt = useRef(0);
  const fallback = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);

  useEffect(() => {
    busyRef.current = busy;
    if (!busy) pending.current = false;
  }, [busy]);
  useEffect(() => () => clearTimeout(fallback.current), []);

  const claim = useCallback(() => {
    if (pending.current) return false;
    pending.current = true;
    claimedAt.current = Date.now();
    clearTimeout(fallback.current);
    // A send that never started (nothing to send) must not block the next one.
    fallback.current = setTimeout(() => {
      if (!busyRef.current) pending.current = false;
    }, SEND_GUARD_FALLBACK_MS);
    return true;
  }, []);
  const justSent = useCallback(() => Date.now() - claimedAt.current < STOP_GRACE_MS, []);
  return useMemo(() => ({ claim, justSent }), [claim, justSent]);
}

const isComposerBusy = (s: AssistantState) =>
  s.thread.isRunning || s.composer.submission !== undefined;
const isThreadRunning = (s: AssistantState) => s.thread.isRunning;

const ThreadHistorySkeleton: FC = () => (
  <div
    data-slot="aui_thread-history-skeleton"
    role="status"
    className="animate-in fade-in fill-mode-both flex flex-col [animation-delay:150ms] animation-duration-[200ms]"
  >
    <span className="sr-only">Loading conversation</span>
    <div className="flex animate-pulse flex-col gap-y-6 motion-reduce:animate-none">
      <div className="bg-muted ml-auto h-9 w-2/5 rounded-xl" />
      <div className="flex flex-col gap-y-2">
        <div className="bg-muted h-4 w-11/12 rounded-md" />
        <div className="bg-muted h-4 w-4/5 rounded-md" />
        <div className="bg-muted h-4 w-3/5 rounded-md" />
      </div>
      <div className="bg-muted ml-auto h-9 w-1/3 rounded-xl" />
      <div className="flex flex-col gap-y-2">
        <div className="bg-muted h-4 w-10/12 rounded-md" />
        <div className="bg-muted h-4 w-2/3 rounded-md" />
      </div>
    </div>
  </div>
);

export const Thread: FC<{ board?: boolean }> = ({ board = false }) => {
  const isEmpty = useAuiState(isNewChatView);
  const composerInput = useRef<HTMLTextAreaElement>(null);

  return (
    <ThreadPrimitive.Root
      className="aui-root aui-thread-root bg-background @container flex h-full min-h-0 flex-col"
    >
      <ThreadPrimitive.Viewport
        turnAnchor={board ? "bottom" : "top"}
        data-slot="aui_thread-viewport"
        className="aui-thread-viewport relative flex min-h-0 flex-1 flex-col overflow-auto"
      >
        <div
          className={cn(
            "aui-thread-content",
            isEmpty && "aui-thread-content-home",
          )}
        >
          {!board && isEmpty && <h1 className="aui-thread-welcome">What can I help you with?</h1>}
          <AuiIf condition={isHistoryLoadingView}>
            <ThreadHistorySkeleton />
          </AuiIf>

          <div
            data-slot="aui_message-group"
            className="aui-message-group"
          >
            <ThreadPrimitive.Messages>
              {() => <ThreadMessage />}
            </ThreadPrimitive.Messages>
          </div>

          {!board && <ThreadPrimitive.ViewportFooter
            className={cn(
              "aui-thread-viewport-footer",
              isEmpty && "aui-empty-composer",
              !isEmpty && "aui-thread-viewport-footer-docked",
            )}
          >
            {!isEmpty && <ThreadScrollToBottom />}
            {isEmpty && <PromptSuggestions onSelect={() => composerInput.current?.focus()} />}
            <Composer isEmpty={isEmpty} inputRef={composerInput} />
            {!isEmpty && (
              <p className="aui-disclaimer">
                Tutor can make mistakes. Check important work with your course materials.
              </p>
            )}
          </ThreadPrimitive.ViewportFooter>}
        </div>
      </ThreadPrimitive.Viewport>
    </ThreadPrimitive.Root>
  );
};

const ThreadMessage: FC = () => {
  const role = useAuiState((s) => s.message.role);
  const isEditing = useAuiState((s) => s.message.composer.isEditing);

  if (isEditing) return <EditComposer />;
  if (role === "user") return <UserMessage />;
  return <AssistantMessage />;
};

const ThreadScrollToBottom: FC = () => {
  return (
    <ThreadPrimitive.ScrollToBottom asChild>
      <TooltipIconButton
        tooltip="Scroll to bottom"
        variant="outline"
        className="aui-thread-scroll-to-bottom absolute -top-12 z-10 self-center rounded-full p-4 disabled:invisible"
      >
        <ArrowDownIcon />
      </TooltipIconButton>
    </ThreadPrimitive.ScrollToBottom>
  );
};

const promptSuggestions = [
  "Check my reasoning on a problem",
  "Help me make a study plan",
  "Explain a concept step by step",
  "Quiz me on a topic",
];

const PromptSuggestions: FC<{ onSelect: () => void }> = ({ onSelect }) => (
  <div className="aui-prompt-suggestions" role="group" aria-label="Suggested starting points">
    {promptSuggestions.map((prompt) => (
      <ThreadPrimitive.Suggestion key={prompt} prompt={prompt} send={false} onClick={onSelect}>
        {prompt}
      </ThreadPrimitive.Suggestion>
    ))}
  </div>
);

const Composer: FC<{ isEmpty: boolean; inputRef: Ref<HTMLTextAreaElement> }> = ({
  isEmpty,
  inputRef,
}) => {
  const dailyLimited = useDailyLimitReached();
  const composerEmpty = useAuiState((s) => s.composer.isEmpty);
  const sendGuard = useSendGuard(isComposerBusy);
  const whiteboardOpen = useWhiteboardOpen();
  const [dictationSupported, setDictationSupported] = useState(false);
  const aui = useAui();
  useEffect(() => {
    const win = window as unknown as { SpeechRecognition?: unknown; webkitSpeechRecognition?: unknown };
    setDictationSupported(Boolean(win.SpeechRecognition ?? win.webkitSpeechRecognition));
  }, []);
  useEffect(() => () => {
    try { aui.composer.stopDictation(); } catch { /* no active dictation */ }
  }, [aui]);

  const onInputKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return;
    if (dailyLimited) {
      event.preventDefault();
      return;
    }
    if (composerEmpty) return;
    if (sendGuard.claim()) clearConcurrentLimit();
    else event.preventDefault();
  };

  return (
    <ComposerPrimitive.Root
      className="aui-composer-root"
      onSubmit={(event) => {
        // Covers any other submit path while Send is disabled.
        if (dailyLimited) event.preventDefault();
      }}
    >
      <ComposerLimitNotice />
      <div data-slot="aui_composer-shell" className="aui-composer-shell">
        <ComposerPrimitive.Attachments>
          {({ attachment }) => (
            <div key={attachment.id}>
              <AttachmentPrimitive.Root
                className="flex min-w-0 items-center gap-2 rounded-lg border bg-background px-2.5 py-2"
              >
                {attachment.type === "image" ? (
                  <ImagePreview file={attachment.file} name={attachment.name} compact />
                ) : (
                  <FileTextIcon className="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
                )}
                <span className="min-w-0 flex-1 truncate text-xs font-medium">
                  <AttachmentPrimitive.Name />
                </span>
                <AttachmentPrimitive.Remove aria-label={`Remove ${attachment.name}`}>
                  <XIcon className="size-4" />
                </AttachmentPrimitive.Remove>
              </AttachmentPrimitive.Root>
              {attachment.status.type === "incomplete" && attachment.status.reason === "error" && (
                <ErrorState title="Could not upload attachment." detail={attachment.status.message || "Remove the file and try again."} />
              )}
            </div>
          )}
        </ComposerPrimitive.Attachments>
        <AttachmentAddError />
        <div className="aui-composer-stack">
          <div className="aui-composer-controls aui-composer-controls-left">
            <ComposerPrimitive.AddAttachment asChild>
              <TooltipIconButton
                tooltip="Attach a PDF or image"
                aria-label="Attach a PDF or image"
                className="aui-composer-attachment"
                side="top"
              >
                <img src={attachmentIcon} alt="" width={24} height={24} />
              </TooltipIconButton>
            </ComposerPrimitive.AddAttachment>
            <button
              type="button"
              aria-pressed={whiteboardOpen}
              aria-label="Whiteboard mode"
              title="Whiteboard mode"
              className="aui-composer-whiteboard"
              onClick={() => setWhiteboardOpen(true)}
            >
              <PencilIcon aria-hidden="true" className="size-4" />
              <span className="aui-composer-whiteboard-label">Whiteboard mode</span>
            </button>
          </div>
          <div className="aui-composer-input-row">
            <ComposerPrimitive.Input
              ref={inputRef}
              placeholder={isEmpty ? "Share a question or an attempt…" : "Reply to your tutor…"}
              className="aui-composer-input"
              rows={1}
              aria-label="Message Tutor"
              onKeyDown={onInputKeyDown}
            />
          </div>
          <div className="aui-composer-controls">
            <ComposerAction dailyLimited={dailyLimited} sendGuard={sendGuard} dictationSupported={dictationSupported} />
          </div>
        </div>
      </div>
    </ComposerPrimitive.Root>
  );
};

const AttachmentAddError: FC = () => {
  const [error, setError] = useState<string | null>(null);
  useAuiEvent("composer.attachmentAddError", () => setError("Choose a PDF, JPEG, PNG, or WebP file up to 4 MiB, then try again."));
  useAuiEvent("composer.attachmentAdd", () => setError(null));
  return error ? <ErrorState title="Could not add attachment." detail={error} /> : null;
};

const ComposerLimitNotice: FC = () => {
  const limit = useChatLimit();
  if (!limit) return null;

  if (limit.reason === "daily_limit") {
    const when = formatReset(limit.resetAt);
    return (
      <div className="aui-composer-notice" role="status" data-reason="daily_limit">
        <div>
          <p className="aui-composer-notice-title">
            {limit.limit
              ? `You've used all ${limit.limit} replies for today.`
              : "You've reached today's reply limit."}
          </p>
          <p>
            {when ? `Chat is available again ${when}.` : "Chat is available again tomorrow."}{" "}
            Your saved chats and files are still here.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="aui-composer-notice" role="status" data-reason="concurrent_limit">
      <div>
        <p className="aui-composer-notice-title">A reply is already running.</p>
        <p>Wait for it to finish in your other tab or window, then send again.</p>
      </div>
      <button
        type="button"
        className="aui-composer-notice-dismiss"
        onClick={() => setChatLimit(null)}
        aria-label="Dismiss notice"
      >
        ×
      </button>
    </div>
  );
};

const ComposerAction: FC<{ dailyLimited: boolean; sendGuard: SendGuard; dictationSupported: boolean }> = ({
  dailyLimited,
  sendGuard,
  dictationSupported,
}) => {
  // Submission may be pending before the model run starts.
  const isSending = useAuiState(
    (s) =>
      s.composer.submission !== undefined &&
      !(s.thread.isRunning && s.thread.capabilities.cancel),
  );
  const isDictating = useAuiState((s) => s.composer.dictation !== undefined);

  return (
    <div className="aui-composer-actions">
      {dictationSupported && !isDictating && (
        <ComposerPrimitive.Dictate asChild>
          <TooltipIconButton tooltip="Dictate" side="top" type="button" variant="ghost" size="icon" className="aui-composer-mic" aria-label="Dictate">
            <MicIcon aria-hidden="true" className="size-4" />
          </TooltipIconButton>
        </ComposerPrimitive.Dictate>
      )}
      {dictationSupported && isDictating && (
        <ComposerPrimitive.StopDictation asChild>
          <TooltipIconButton tooltip="Stop listening" side="top" type="button" variant="ghost" size="icon" className="aui-composer-mic" aria-label="Stop listening">
            <SquareIcon aria-hidden="true" className="size-4" />
          </TooltipIconButton>
        </ComposerPrimitive.StopDictation>
      )}
      <div className="aui-composer-submit">
        <AuiIf
          condition={(s) =>
            !s.composer.canCancel ||
            (s.thread.voice !== undefined &&
              s.composer.submission === undefined)
          }
        >
          <ComposerPrimitive.Send
            asChild
            disabled={dailyLimited}
            onClick={(event: MouseEvent<HTMLButtonElement>) => {
              if (sendGuard.claim()) clearConcurrentLimit();
              else event.preventDefault();
            }}
          >
            <TooltipIconButton
              tooltip={dailyLimited ? "Daily reply limit reached" : "Send message"}
              side="top"
              type="button"
              variant="default"
              size="icon"
              className="aui-composer-send"
              aria-label="Send message"
            >
              <ArrowUpIcon aria-hidden="true" className="size-[18px]" strokeWidth={1.8} />
            </TooltipIconButton>
          </ComposerPrimitive.Send>
        </AuiIf>
        <AuiIf
          condition={(s) =>
            s.composer.canCancel &&
            (s.thread.voice === undefined ||
              s.composer.submission !== undefined)
          }
        >
          <ComposerPrimitive.Cancel
            asChild
            onClick={(event: MouseEvent<HTMLButtonElement>) => {
              if (sendGuard.justSent()) event.preventDefault();
            }}
          >
            <Button
              type="button"
              variant="default"
              size="icon"
              className="aui-composer-cancel"
              aria-label={isSending ? "Cancel sending" : "Stop generating"}
            >
              <SquareIcon className="aui-composer-cancel-icon size-3.5 fill-current" />
            </Button>
          </ComposerPrimitive.Cancel>
        </AuiIf>
      </div>
    </div>
  );
};

const AssistantMessage: FC = () => {
  return (
    <MessagePrimitive.Root
      data-slot="aui_assistant-message-root"
      data-role="assistant"
      className="group/message-root relative -mb-7.5 pb-7.5"
    >
      <MessageDaySeparator />
      <div
        data-slot="aui_assistant-message-content"
        className="wrap-break-word"
      >
     <MessageTimestamp />
        <MessagePrimitive.Unstable_PartsGrouped
          groupingFunction={groupAdjacentTools}
          components={{
            Text: DeferredMarkdown,
            Image: MessageImage,
            Group: ActivityGroup,
            tools: {
              by_name: {
                load_skill: SkillToolStatus,
                web_search: WebSearchToolStatus,
                suggest_next_prompts: FollowupSuggestions,
              },
            },
          }}
        />
        <AssistantWaiting />
      </div>

      <AssistantError />

      <div
        data-slot="aui_assistant-message-footer"
        className="aui-assistant-footer flex items-center"
      >
        <BranchPicker />
        <AssistantActionBar />
      </div>
    </MessagePrimitive.Root>
  );
};

const AssistantError: FC = () => {
  const aui = useAui();
  const isRunning = useAuiState((s) => s.thread.isRunning);
  const error = useAuiState((s) =>
    s.message.status?.type === "incomplete" &&
      s.message.status.reason === "error"
      ? s.message.status.error
      : undefined,
  );

  const dailyLimited = useDailyLimitReached();
  const retryGuard = useSendGuard(isThreadRunning);
  const { title, detail } = describeChatError(error);

  useEffect(() => {
    if (error !== undefined) recordChatError(error);
  }, [error]);

  return (
    <MessagePrimitive.Error>
      <div className="mt-2">
        <ErrorState
          title={title}
          detail={detail}
          retrying={isRunning}
          // Retry regenerates the reply, so it follows the same daily limit as Regenerate.
          retryDisabled={dailyLimited}
          onRetry={() => {
            if (dailyLimited || !retryGuard.claim()) return;
            clearConcurrentLimit();
            aui.message().reload();
          }}
        />
      </div>
    </MessagePrimitive.Error>
  );
};

const AssistantActionBar: FC = () => {
  const dailyLimited = useDailyLimitReached();
  const regenerateGuard = useSendGuard(isThreadRunning);

  return (
    <ActionBarPrimitive.Root
      hideWhenRunning
      autohide="never"
      className="aui-assistant-action-bar-root flex items-center gap-1 text-muted-foreground"
    >
      <ActionBarPrimitive.Copy asChild>
        <TooltipIconButton tooltip="Copy response" className="aui-message-action">
          <AuiIf condition={(s) => s.message.isCopied}>
            <CheckIcon className="animate-in fade-in duration-200 ease-out" />
          </AuiIf>
          <AuiIf condition={(s) => !s.message.isCopied}>
            <CopyIcon className="animate-in fade-in duration-150" />
          </AuiIf>
          <span aria-hidden="true">Copy</span>
        </TooltipIconButton>
      </ActionBarPrimitive.Copy>
      <ActionBarPrimitive.Reload
        asChild
        disabled={dailyLimited}
        onClick={(event: MouseEvent<HTMLButtonElement>) => {
          if (regenerateGuard.claim()) clearConcurrentLimit();
          else event.preventDefault();
        }}
      >
        <TooltipIconButton tooltip="Regenerate response" className="aui-message-action">
          <RefreshCwIcon />
          <span aria-hidden="true">Regenerate</span>
        </TooltipIconButton>
      </ActionBarPrimitive.Reload>
      <ActionBarMorePrimitive.Root>
        <ActionBarMorePrimitive.Trigger asChild>
          <TooltipIconButton
            tooltip="More message actions"
            className="data-[state=open]:bg-accent"
          >
            <MoreHorizontalIcon />
          </TooltipIconButton>
        </ActionBarMorePrimitive.Trigger>
        <ActionBarMorePrimitive.Content
          side="bottom"
          align="start"
          sideOffset={6}
          className="aui-action-bar-more-content bg-popover/95 text-popover-foreground data-[state=open]:fade-in-0 data-[state=open]:animate-in data-[state=closed]:fade-out-0 data-[state=closed]:animate-out duration-250 ease-out z-50 min-w-32 overflow-hidden rounded-xl border p-1.5 shadow-lg backdrop-blur-sm"
        >
          <ActionBarPrimitive.ExportMarkdown asChild>
            <ActionBarMorePrimitive.Item className="aui-action-bar-more-item hover:bg-accent hover:text-accent-foreground focus:bg-accent focus:text-accent-foreground flex cursor-pointer items-center gap-2 rounded-lg px-2.5 py-1.5 text-sm outline-none select-none">
              <DownloadIcon className="size-4" />
              Export as Markdown
            </ActionBarMorePrimitive.Item>
          </ActionBarPrimitive.ExportMarkdown>
        </ActionBarMorePrimitive.Content>
      </ActionBarMorePrimitive.Root>
    </ActionBarPrimitive.Root>
  );
};

const MessageImage: FC<ImageMessagePartProps> = ({ image, filename }) => {
  const duplicate = useAuiState((s) => s.message.attachments?.some((attachment) => attachment.type === "image" && (image === `/api/attachments/${attachment.id}` || image === attachment.id)));
  if (duplicate) return null;
  return <ImagePreview src={image} name={filename || "Image"} />;
};

const UserMessage: FC = () => {
  return (
    <MessagePrimitive.Root
      data-slot="aui_user-message-root"
      className="group/message-root grid grid-cols-[minmax(36px,1fr)_auto] content-start [&:where(>*)]:col-start-2"
      data-role="user"
    >
      <MessageDaySeparator />
      <div className="aui-user-message-content-wrapper relative col-start-2 min-w-0">
        <div className="aui-user-message-content peer wrap-break-word empty:hidden">
          <MessagePrimitive.Parts components={{ Image: MessageImage }} />
        </div>
        <MessageTimestamp align="end" />
        <MessagePrimitive.Attachments>
          {({ attachment }) => (
            attachment.type === "image" ? (
              <div className="mt-2"><ImagePreview src={`/api/attachments/${encodeURIComponent(attachment.id)}`} name={attachment.name} /></div>
            ) : (
              <a href={`/api/attachments/${encodeURIComponent(attachment.id)}`} target="_blank" rel="noreferrer" className="mt-2 flex max-w-64 items-center gap-2 rounded-lg border bg-background p-2 text-xs hover:bg-muted">
                <FileTextIcon className="size-4" />
                <span className="min-w-0 truncate">{attachment.name}</span>
              </a>
            )
          )}
        </MessagePrimitive.Attachments>
        <div className="aui-user-action-bar-wrapper pointer-events-none absolute inset-s-0 top-1/2 -translate-x-full -translate-y-1/2 pe-2 opacity-0 transition-opacity group-focus-within/message-root:pointer-events-auto group-focus-within/message-root:opacity-100 group-hover/message-root:pointer-events-auto group-hover/message-root:opacity-100 peer-empty:hidden rtl:translate-x-full">
          <UserActionBar />
        </div>
      </div>

      <BranchPicker
        data-slot="aui_user-branch-picker"
        className="col-span-full col-start-1 -me-1 justify-end"
      />
    </MessagePrimitive.Root>
  );
};

const UserActionBar: FC = () => {
  return (
    <ActionBarPrimitive.Root
      hideWhenRunning
      autohide="never"
      className="aui-user-action-bar-root flex flex-col items-end"
    >
      <ActionBarPrimitive.Edit asChild>
        <TooltipIconButton tooltip="Edit message" className="aui-user-action-edit">
          <PencilIcon />
        </TooltipIconButton>
      </ActionBarPrimitive.Edit>
    </ActionBarPrimitive.Root>
  );
};

const EditComposer: FC = () => {
  // Saving an edit sends it as a new message, so it follows the daily limit too.
  const dailyLimited = useDailyLimitReached();

  return (
    <MessagePrimitive.Root
      data-slot="aui_edit-composer-wrapper"
      className="flex flex-col px-2 [contain-intrinsic-size:auto_200px] [content-visibility:auto]"
    >
      <ComposerPrimitive.Root className="aui-edit-composer-root border-foreground/10 focus-within:border-foreground/25 ms-auto flex w-full max-w-[85%] cursor-text flex-col rounded-(--composer-radius) border bg-(--composer-bg) shadow-[0_4px_16px_-8px_rgba(0,0,0,0.08),0_1px_2px_rgba(0,0,0,0.04)] transition-[border-color]">
        <ComposerPrimitive.Input
          aria-label="Edit message"
          name="edited-message"
          onKeyDown={(event) => {
            if (dailyLimited && event.key === "Enter" && !event.shiftKey) event.preventDefault();
          }}
          className="aui-edit-composer-input text-foreground min-h-14 w-full resize-none bg-transparent px-4 pt-3 pb-1 text-base outline-none"
          autoFocus
        />
        <div className="aui-edit-composer-footer mx-2.5 mb-2.5 flex items-center gap-1.5 self-end">
          <ComposerPrimitive.Cancel asChild>
            <Button variant="ghost" size="sm" className="h-8 px-3">
              Cancel
            </Button>
          </ComposerPrimitive.Cancel>
          <ComposerPrimitive.Send asChild disabled={dailyLimited}>
            <Button size="sm" className="h-8 px-3">
              Save
            </Button>
          </ComposerPrimitive.Send>
        </div>
      </ComposerPrimitive.Root>
    </MessagePrimitive.Root>
  );
};

const BranchPicker: FC<BranchPickerPrimitive.Root.Props> = ({
  className,
  ...rest
}) => {
  return (
    <BranchPickerPrimitive.Root
      hideWhenSingleBranch
      className={cn(
        "aui-branch-picker-root text-muted-foreground -ms-2 me-2 inline-flex items-center text-xs",
        className,
      )}
      {...rest}
    >
      <BranchPickerPrimitive.Previous asChild>
        <TooltipIconButton tooltip="Previous response">
          <ChevronLeftIcon />
        </TooltipIconButton>
      </BranchPickerPrimitive.Previous>
      <span className="aui-branch-picker-state font-medium">
        <BranchPickerPrimitive.Number /> / <BranchPickerPrimitive.Count />
      </span>
      <BranchPickerPrimitive.Next asChild>
        <TooltipIconButton tooltip="Next response">
          <ChevronRightIcon />
        </TooltipIconButton>
      </BranchPickerPrimitive.Next>
    </BranchPickerPrimitive.Root>
  );
};
