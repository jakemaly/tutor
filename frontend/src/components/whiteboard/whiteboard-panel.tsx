import { ErrorState } from "@/components/error-state";
import { useEffect, useId, type ReactNode, useRef, useState, type FormEvent } from "react";
import { useAui, useAuiState, type DictationAdapter, WebSpeechDictationAdapter } from "@assistant-ui/react";
import { ArrowUpIcon, MessageCircleIcon, ScanIcon, XIcon, FileTextIcon, ChevronDownIcon, SquareIcon, PencilIcon, MicIcon } from "lucide-react";
import { useWhiteboardOpen, setWhiteboardOpen } from "@/lib/ui-state";
import attachmentIcon from "@/assets/attachment.svg";
import {
  ArrowDownToolbarItem,
  ArrowLeftToolbarItem,
  ArrowRightToolbarItem,
  ArrowToolbarItem,
  ArrowUpToolbarItem,
  AssetToolbarItem,
  CheckBoxToolbarItem,
  CloudToolbarItem,
  DefaultToolbar,
  DiamondToolbarItem,
  DrawToolbarItem,
  EllipseToolbarItem,
  EraserToolbarItem,
  FrameToolbarItem,
  HandToolbarItem,
  HeartToolbarItem,
  HexagonToolbarItem,
  HighlightToolbarItem,
  LaserToolbarItem,
  LineToolbarItem,
  NoteToolbarItem,
  OvalToolbarItem,
  PORTRAIT_BREAKPOINT,
  RectangleToolbarItem,
  RhombusToolbarItem,
  SelectToolbarItem,
  StarToolbarItem,
  TextToolbarItem,
  Tldraw,
  TldrawUiButton,
  TldrawUiButtonIcon,
  TriangleToolbarItem,
  XBoxToolbarItem,
  useBreakpoint,
  useEditor,
  useTools,
  useQuickReactor,
  useValue,
  type Editor,
  type TLComponents,
  type TLEventInfo,
} from "tldraw";
import "tldraw/tldraw.css";
import { buildWhiteboardPrompt, exportSelection } from "@/lib/whiteboard-snapshot";
import { draftStore } from "@/lib/whiteboard-draft";
import { ImagePreview } from "@/components/assistant-ui/elements/image-preview";
import { attachmentAdapter, MAX_FILE_SIZE, uploadAttachment } from "@/lib/attachments";
import { useDailyLimitReached } from "@/lib/chat-limits";

const LICENSE_KEY = import.meta.env.VITE_TLDRAW_LICENSE_KEY;

/** Distance between neighbouring dots in page units at 100% zoom. */
const DOT_SPACING = 24;

/** Isometric (triangular) dot lattice that pans and zooms with the canvas. */
function IsometricDotBackground() {
  const editor = useEditor();
  const patternId = `whiteboard-dots-${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const layer = useRef<SVGSVGElement>(null);
  const zoom = useValue("zoom", () => editor.getZoomLevel(), [editor]);

  // Double or halve the spacing so the dots stay readable at any zoom level.
  let spacing = DOT_SPACING * zoom;
  while (spacing < 12) spacing *= 2;
  while (spacing > 48) spacing /= 2;
  const rowPair = spacing * Math.sqrt(3);
  useQuickReactor("pan whiteboard grid", () => {
    const { x, y, z } = editor.getCamera();
    if (!layer.current) return;
    const dx = ((x * z) % spacing - spacing) % spacing;
    const dy = ((y * z) % rowPair - rowPair) % rowPair;
    layer.current.style.transform = `translate3d(${dx}px, ${dy}px, 0)`;
  }, [editor, spacing, rowPair]);

  return (
    <div className="tl-background">
      <svg ref={layer} className="whiteboard-dots" aria-hidden="true">
        <defs>
          <pattern
            id={patternId}
            width={spacing}
            height={rowPair}
            patternUnits="userSpaceOnUse"
          >
            <circle cx={0} cy={0} r={1.25} />
            <circle cx={spacing} cy={0} r={1.25} />
            <circle cx={spacing / 2} cy={rowPair / 2} r={1.25} />
            <circle cx={0} cy={rowPair} r={1.25} />
            <circle cx={spacing} cy={rowPair} r={1.25} />
          </pattern>
        </defs>
        <rect width="100%" height="100%" fill={`url(#${patternId})`} />
      </svg>
    </div>
  );
}

/** Tools shown directly in the phone tool list; the shapes after them fold into "more". */
const MOBILE_MAIN_TOOLS = 8;

/** Tldraw's default tools, reordered so the most used ones sit at the top on phones. */
function MobileToolbarContent() {
  return (
    <>
      <SelectToolbarItem />
      <TextToolbarItem />
      <DrawToolbarItem />
      <EraserToolbarItem />
      <HandToolbarItem />
      <ArrowToolbarItem />
      <NoteToolbarItem />
      <AssetToolbarItem />

      <RectangleToolbarItem />
      <EllipseToolbarItem />
      <TriangleToolbarItem />
      <DiamondToolbarItem />

      <HexagonToolbarItem />
      <OvalToolbarItem />
      <RhombusToolbarItem />
      <StarToolbarItem />

      <CloudToolbarItem />
      <HeartToolbarItem />
      <XBoxToolbarItem />
      <CheckBoxToolbarItem />

      <ArrowLeftToolbarItem />
      <ArrowUpToolbarItem />
      <ArrowDownToolbarItem />
      <ArrowRightToolbarItem />

      <LineToolbarItem />
      <HighlightToolbarItem />
      <LaserToolbarItem />
      <FrameToolbarItem />
    </>
  );
}

/** Phone-sized boards collapse the tool bar into a single top-left button. */
function WhiteboardToolbar() {
  const breakpoint = useBreakpoint();
  if (breakpoint < PORTRAIT_BREAKPOINT.MOBILE_SM) return <MobileToolbar />;
  // Show the tool bar as a vertical column on the left of the board instead of along the bottom.
  return <DefaultToolbar orientation="vertical" />;
}

function MobileToolbar() {
  const editor = useEditor();
  const tools = useTools();
  const [open, setOpen] = useState(false);
  const activeToolId = useValue("current tool id", () => editor.getCurrentToolId(), [editor]);
  const activeIcon = tools[activeToolId]?.icon ?? "tool-pointer";

  // Retract the tool list as soon as the learner touches the board itself.
  useEffect(() => {
    if (!open) return;
    const handleEvent = (info: TLEventInfo) => {
      if (info.type === "pointer" && info.name === "pointer_down") setOpen(false);
    };
    editor.on("event", handleEvent);
    return () => {
      editor.off("event", handleEvent);
    };
  }, [editor, open]);

  return (
    <div className="whiteboard-mobile-toolbar">
      <TldrawUiButton
        type="icon"
        className="whiteboard-mobile-toolbar-trigger"
        aria-label="Tools"
        aria-expanded={open}
        onClick={() => setOpen((value) => !value)}
      >
        <TldrawUiButtonIcon icon={activeIcon} />
      </TldrawUiButton>
      {open && (
        <DefaultToolbar
          orientation="vertical"
          minItems={MOBILE_MAIN_TOOLS}
          maxItems={MOBILE_MAIN_TOOLS}
        >
          <MobileToolbarContent />
        </DefaultToolbar>
      )}
    </div>
  );
}

const COMPONENTS: TLComponents = {
  Toolbar: WhiteboardToolbar,
  Background: IsometricDotBackground,
};

const BOARD_OPTIONS = { maxFontsToLoadBeforeRender: 0 };

export default function WhiteboardPanel({ threadId, persistenceKey, open = true, draftKey, children }: { children?: ReactNode; threadId: string; persistenceKey: string | undefined; open?: boolean; draftKey?: string }) {
  const [editor, setEditor] = useState<Editor | null>(null);
  const [asked, setAsked] = useState(false);
  const [hasLegacyBoard, setHasLegacyBoard] = useState(false);
  const [legacyOpen, setLegacyOpen] = useState(false);

  useEffect(() => {
    if (!open) editor?.blur();
  }, [editor, open]);

  useEffect(() => {
    let active = true;
    const check = async () => {
      try {
        const name = "TLDRAW_DOCUMENT_v2tutor-whiteboard";
        const exists = typeof indexedDB.databases === "function"
          ? (await indexedDB.databases()).some((database) => database.name === name)
          : JSON.parse(localStorage.getItem("TLDRAW_DB_NAME_INDEX_v2") || "[]").includes(name);
        if (active) setHasLegacyBoard(exists);
      } catch {
        if (active) setHasLegacyBoard(false);
      }
    };
    void check();
    return () => { active = false; };
  }, []);

  return (
    <div className="whiteboard-panel" aria-label="Whiteboard">
      {hasLegacyBoard && <button type="button" className="new-chat-button" onClick={() => { setEditor(null); setLegacyOpen(!legacyOpen); }}>
        {legacyOpen ? "Return to chat whiteboard" : "Open previous local whiteboard"}
      </button>}
      <div className="whiteboard-canvas">
        <Tldraw
          key={legacyOpen ? "legacy" : persistenceKey}
          colorScheme="system"
          persistenceKey={legacyOpen ? "tutor-whiteboard" : persistenceKey}
          licenseKey={LICENSE_KEY}
          components={COMPONENTS}
          options={BOARD_OPTIONS}
          onMount={(mounted) => {
            // Fit the saved drawing in view (never zooming past 100%) instead of restoring the
            // last camera offset. Wait a frame so the viewport size has been measured.
            requestAnimationFrame(() => {
              const bounds = mounted.getCurrentPageBounds();
              if (bounds) mounted.zoomToBounds(bounds, { targetZoom: 1, inset: 32 });
            });
            setEditor(mounted);
          }}
        />
      </div>
      {open && editor && !legacyOpen && (
        <AskBar editor={editor} threadId={threadId} draftKey={draftKey ?? threadId} asked={asked} onSent={() => setAsked(true)}>
          {children}
        </AskBar>
      )}
    </div>
  );
}

function DraftFile({ file }: { file: File }) {
  const [url, setUrl] = useState<string>();
  useEffect(() => {
    if (file.type !== "application/pdf") return;
    const src = URL.createObjectURL(file);
    setUrl(src);
    return () => URL.revokeObjectURL(src);
  }, [file]);
  if (file.type !== "application/pdf") return <ImagePreview compact file={file} name={file.name} />;
  return <a href={url} target="_blank" rel="noopener noreferrer" aria-label={`Preview ${file.name}`}>
    <FileTextIcon size={24} /><span className="truncate max-w-full">{file.name}</span>
  </a>;
}

function AskBar({ editor, threadId, draftKey, asked, onSent, children }: {
  editor: Editor;
  threadId: string;
  draftKey: string;
  asked: boolean;
  onSent: () => void;
  children?: ReactNode;
}) {
  const [expanded, setExpanded] = useState(false);
  const [files, setFiles] = useState<File[]>(() => draftStore.get(draftKey)?.files ?? []);
  const picker = useRef<HTMLInputElement>(null);
  const aui = useAui();
  const isRunning = useAuiState((s) => s.thread.isRunning);
  // Asking about the board sends a message, so it follows the daily limit like Send.
  const dailyLimited = useDailyLimitReached();
  const selectedIds = useValue("selected shape ids", () => editor.getSelectedShapeIds(), [editor]);
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);
  const [prompt, setPrompt] = useState(() => draftStore.get(draftKey)?.prompt ?? "");
  useEffect(() => { draftStore.set(draftKey, { prompt, files }); }, [draftKey, prompt, files]);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const whiteboardOpen = useWhiteboardOpen();
  const [listening, setListening] = useState(false);
  const [dictationSupported, setDictationSupported] = useState(false);
  const sessionRef = useRef<DictationAdapter.Session | null>(null);
  const dictationBaseRef = useRef("");
  const endCheckRef = useRef<ReturnType<typeof setInterval> | null>(null);
  useEffect(() => {
    setDictationSupported(WebSpeechDictationAdapter.isSupported());
    return () => {
      if (endCheckRef.current) clearInterval(endCheckRef.current);
      sessionRef.current?.cancel();
    };
  }, []);

  const hasSelection = selectedIds.length > 0;
  const addFiles = (incoming: File[]) => {
    if (sending) return;
    if (incoming.some(file => !attachmentAdapter.accept.split(",").includes(file.type))) {
      setError("Choose a PDF, JPEG, PNG, or WebP file.");
      return;
    }
    if (incoming.some(file => file.size > MAX_FILE_SIZE)) {
      setError("Attachments must be 4 MiB or smaller.");
      return;
    }
    setError(null);
    setFiles(current => [...current, ...incoming]);
  };
  const disabled = (!hasSelection && !prompt.trim() && !files.length) || isRunning || sending || dailyLimited;

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (disabled) return;
    if (sessionRef.current) {
      if (endCheckRef.current) { clearInterval(endCheckRef.current); endCheckRef.current = null; }
      void sessionRef.current.stop();
      sessionRef.current = null;
      setListening(false);
    }
    const abort = new AbortController();
    controller.current = abort;
    setSending(true);
    setError(null);
    const uploaded: Awaited<ReturnType<typeof uploadAttachment>>[] = [];
    try {
      const selection = hasSelection ? await exportSelection(editor, selectedIds) : null;
      const pending = selection ? [...files, selection.file] : files;
      for (const file of pending) {
        abort.signal.throwIfAborted();
        if (aui.threads.getState().mainThreadId !== threadId) return;
        uploaded.push(await uploadAttachment(file, abort.signal));
      }
      if (abort.signal.aborted || aui.threads.getState().mainThreadId !== threadId) return;
      const text = selection ? buildWhiteboardPrompt(prompt, selection.texts) : prompt.trim();
      aui.thread.append({
        content: text ? [{ type: "text", text }] : [],
        attachments: [...uploaded],
      });
      uploaded.length = 0;
      if (selection) editor.selectNone();
      setPrompt("");
      setFiles([]);
      setExpanded(true);
      onSent();
    } catch (cause) {
      if (!abort.signal.aborted) setError(cause instanceof Error && cause.message === "The selection is too large to send. Select a smaller area."
        ? cause.message : "Check your connection and try again.");
    } finally {
      for (const item of uploaded) void attachmentAdapter.remove(item).catch(() => {});
      if (!abort.signal.aborted) setSending(false);
      if (controller.current === abort) controller.current = null;
    }
  };

  return (
    <div className="whiteboard-dock">
      {expanded && <section aria-label="Chat">{children}</section>}
      <form className="whiteboard-ask" onSubmit={submit}>
        {files.length > 0 && <div className="board-files">
          {files.map((file, index) => <div className="board-file" key={index}>
            <DraftFile file={file} />
            <button type="button" disabled={sending} aria-label={`Remove ${file.name}`} onClick={() => {
              setFiles(current => current.filter((_, i) => i !== index));
              setError(null);
            }}><XIcon size={16} /></button>
          </div>)}
        </div>}
        <input hidden type="file" multiple ref={picker} accept={attachmentAdapter.accept} onChange={event => {
          addFiles(Array.from(event.target.files ?? []));
          event.target.value = "";
        }} />
        <div className="whiteboard-ask-row">
        <div className="whiteboard-ask-controls whiteboard-ask-controls-left">
          <button type="button" className="board-chat-toggle" disabled={sending} aria-label="Attach a PDF or image" onClick={() => picker.current?.click()}>
            <img src={attachmentIcon} alt="" width={24} height={24} />
          </button>
          <button type="button" className="board-whiteboard-toggle" aria-pressed={whiteboardOpen} aria-label="Whiteboard mode" title="Whiteboard mode" disabled={sending} onClick={() => setWhiteboardOpen(false)}>
            <PencilIcon size={20} aria-hidden="true" />
            <span>Whiteboard mode</span>
          </button>
        </div>
        <div className="whiteboard-ask-input-row">
          {hasSelection && <ScanIcon size={20} aria-hidden="true" className="shrink-0" />}
          <textarea
            className="whiteboard-ask-input"
            rows={1}
            readOnly={sending}
            onPaste={event => {
              if (!event.clipboardData.files.length) return;
              event.preventDefault();
              addFiles(Array.from(event.clipboardData.files));
            }}
            value={prompt}
            onChange={(event) => { if (listening) dictationBaseRef.current = event.target.value; setPrompt(event.target.value); }}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                event.currentTarget.form?.requestSubmit();
              }
            }}
            placeholder={hasSelection ? "Ask about this selection…" : "Ask about the whiteboard…"}
            aria-label={hasSelection ? "Question about the selected whiteboard area" : "Ask about the whiteboard"}
          />
        </div>
        <div className="whiteboard-ask-controls">
        {dictationSupported && !isRunning && !sending && (
          <button type="button" className="board-chat-toggle" aria-label={listening ? "Stop listening" : "Dictate"} aria-pressed={listening} onClick={() => {
            if (listening) {
              if (sessionRef.current) {
                if (endCheckRef.current) { clearInterval(endCheckRef.current); endCheckRef.current = null; }
                void sessionRef.current.stop();
                sessionRef.current = null;
                setListening(false);
              }
              return;
            }
            try {
              dictationBaseRef.current = prompt;
              const session = new WebSpeechDictationAdapter().listen();
              sessionRef.current = session;
              setListening(true);
              session.onSpeech((result) => {
                if (result.isFinal === false) {
                  const base = dictationBaseRef.current;
                  setPrompt(base ? `${base} ${result.transcript}` : result.transcript);
                } else {
                  const base = dictationBaseRef.current;
                  dictationBaseRef.current = base ? `${base} ${result.transcript}` : result.transcript;
                  setPrompt(dictationBaseRef.current);
                }
              });
              endCheckRef.current = setInterval(() => {
                if (!sessionRef.current || sessionRef.current.status.type === "ended") {
                  if (endCheckRef.current) { clearInterval(endCheckRef.current); endCheckRef.current = null; }
                  sessionRef.current = null;
                  setListening(false);
                }
              }, 100);
            } catch { setListening(false); }
          }}>
            {listening ? <SquareIcon size={20} aria-hidden="true" /> : <MicIcon size={20} aria-hidden="true" />}
          </button>
        )}
        {asked && (
          <button type="button" aria-label={expanded ? "Hide chat" : "Show chat"} aria-expanded={expanded} className="board-chat-toggle" onClick={() => setExpanded(!expanded)}>
            {expanded ? <ChevronDownIcon size={20} /> : <MessageCircleIcon size={19} />}
          </button>
        )}
        {isRunning ? <button type="button" className="whiteboard-ask-send" aria-label="Stop response" onClick={() => aui.thread.cancelRun()}>
          <SquareIcon size={16} fill="currentColor" />
        </button> : <button
          type="submit"
          className="whiteboard-ask-send"
          disabled={disabled}
          aria-label="Send message"
        >
          <ArrowUpIcon size={21} aria-hidden="true" />
        </button>}
        {sending && <button type="button" className="min-h-10 px-3" onClick={() => { controller.current?.abort(); controller.current = null; setSending(false); }}>Cancel</button>}
        </div>
        </div>
        {error && (
          <ErrorState className="whiteboard-ask-error" title="Could not send." detail={error} />
        )}
      </form>
    </div>
  );
}
