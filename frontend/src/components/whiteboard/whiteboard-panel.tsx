import { ErrorState } from "@/components/error-state";
import { useEffect, useId, useLayoutEffect, useRef, useState, type FormEvent } from "react";
import { useAui, useAuiState } from "@assistant-ui/react";
import { ArrowUpIcon, MessageCircleIcon, ScanIcon } from "lucide-react";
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
import { attachmentAdapter, uploadAttachment } from "@/lib/attachments";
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

export default function WhiteboardPanel({ threadId, persistenceKey, open = true, split = false, onSent }: { split?: boolean; onSent?: () => void; threadId: string; persistenceKey: string; open?: boolean }) {
  const [editor, setEditor] = useState<Editor | null>(null);
  const [asked, setAsked] = useState(false);
  const wasSplit = useRef(split);
  useLayoutEffect(() => {
    if (open && editor && split !== wasSplit.current) {
      editor.updateViewportScreenBounds(editor.getContainer(), true);
    }
    wasSplit.current = split;
  }, [editor, open, split]);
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
        <AskBar
          split={split}
          editor={editor}
          threadId={threadId}
          onShowChat={asked ? onSent : undefined}
          onSent={() => { setAsked(true); onSent?.(); }}
        />
      )}
    </div>
  );
}

function AskBar({ editor, threadId, split, onSent, onShowChat }: {
  editor: Editor;
  threadId: string;
  split: boolean;
  onSent: () => void;
  onShowChat?: () => void;
}) {
  const aui = useAui();
  const isRunning = useAuiState((s) => s.thread.isRunning);
  // Asking about the board sends a message, so it follows the daily limit like Send.
  const dailyLimited = useDailyLimitReached();
  const selectedIds = useValue("selected shape ids", () => editor.getSelectedShapeIds(), [editor]);
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);
  const [prompt, setPrompt] = useState("");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const hasSelection = selectedIds.length > 0;
  const disabled = (!hasSelection && !prompt.trim()) || isRunning || sending || dailyLimited;

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (disabled) return;
    if (!hasSelection) {
      aui.thread.append({ content: [{ type: "text", text: prompt.trim() }] });
      setPrompt("");
      onSent();
      return;
    }
    const abort = new AbortController();
    controller.current = abort;
    setSending(true);
    setError(null);
    try {
      const { file, texts } = await exportSelection(editor, selectedIds);
      abort.signal.throwIfAborted();
      if (aui.threads.getState().mainThreadId !== threadId) return;
      const attachment = await uploadAttachment(file, abort.signal);
      if (abort.signal.aborted || aui.threads.getState().mainThreadId !== threadId) {
        void attachmentAdapter.remove(attachment).catch(() => {});
        return;
      }
      aui.thread.append({
        content: [{ type: "text", text: buildWhiteboardPrompt(prompt, texts) }],
        attachments: [attachment],
      });
      editor.selectNone();
      setPrompt("");
      onSent();
    } catch (cause) {
      if (!abort.signal.aborted) setError(cause instanceof Error && cause.message === "The selection is too large to send. Select a smaller area."
        ? cause.message : "Check your connection and try again.");
    } finally {
      if (!abort.signal.aborted) setSending(false);
      if (controller.current === abort) controller.current = null;
    }
  };

  if (split && !hasSelection && !sending && !error) return null;

  return (
    <form className="whiteboard-ask" onSubmit={submit}>
      {hasSelection && <ScanIcon size={20} aria-hidden="true" />}
      <textarea
        className="whiteboard-ask-input"
        rows={1}
        value={prompt}
        onChange={(event) => setPrompt(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
            event.preventDefault();
            event.currentTarget.form?.requestSubmit();
          }
        }}
        placeholder={hasSelection ? "Ask about this selection…" : "Ask about the whiteboard…"}
        aria-label={hasSelection ? "Question about the selected whiteboard area" : "Ask about the whiteboard"}
      />
      {!split && onShowChat && (
        <button type="button" aria-label="Show chat" className="board-chat-toggle" onClick={onShowChat}>
          <MessageCircleIcon size={19} />
        </button>
      )}
      <button
        type="submit"
        className="whiteboard-ask-send"
        disabled={disabled}
        aria-label={hasSelection ? "Send selection to tutor" : "Send question"}
      >
        <ArrowUpIcon size={21} aria-hidden="true" />
      </button>
      {sending && <button type="button" onClick={() => { controller.current?.abort(); controller.current = null; setSending(false); }}>Cancel</button>}
      {error && (
        <ErrorState className="whiteboard-ask-error" title="Could not send selection." detail={error} />
      )}
    </form>
  );
}
