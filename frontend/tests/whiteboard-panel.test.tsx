import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

const mocks = vi.hoisted(() => ({
  threadId: "thread-1",
  append: vi.fn(),
  exportSelection: vi.fn(),
  uploadAttachment: vi.fn(),
  remove: vi.fn(),
  boardKey: "",
}));
vi.mock("@assistant-ui/react", async () => {
  const actual = await vi.importActual<typeof import("@assistant-ui/react")>("@assistant-ui/react");
  return {
    ...actual,
    useAui: () => ({ thread: { append: mocks.append }, threads: { getState: () => ({ mainThreadId: mocks.threadId }) } }),
    useAuiState: () => false,
  };
});
vi.mock("../src/lib/chat-limits", () => ({ useDailyLimitReached: () => false }));
vi.mock("../src/lib/whiteboard-snapshot", () => ({ exportSelection: mocks.exportSelection, buildWhiteboardPrompt: () => "question" }));
vi.mock("../src/lib/attachments", () => ({ uploadAttachment: mocks.uploadAttachment, attachmentAdapter: { remove: mocks.remove } }));
vi.mock("tldraw", async () => {
  const React = await import("react");
  const editor = { getSelectedShapeIds: () => ["shape"], getCurrentPageBounds: () => null };
  return new Proxy({
    Tldraw: ({ onMount, persistenceKey }: { onMount: (value: unknown) => void; persistenceKey: string }) => {
      mocks.boardKey = persistenceKey;
      React.useEffect(() => { onMount(editor); }, [onMount]);
      return <div>Canvas</div>;
    },
    useValue: (_name: string, get: () => unknown) => get(),
  }, { get: (target, key) => key === "then" ? undefined : key in target ? Reflect.get(target, key) : () => null });
});

import WhiteboardPanel from "../src/components/whiteboard/whiteboard-panel";

class MockRecognition {
  static instances: MockRecognition[] = [];
  static stopCount = 0;
  static abortCount = 0;
  lang = "";
  continuous = false;
  interimResults = false;
  listeners: Record<string, ((event: unknown) => void)[]> = {};
  constructor() { MockRecognition.instances.push(this); }
  start() { this.listeners.start?.forEach((cb) => cb({})); }
  stop() { MockRecognition.stopCount++; this.listeners.end?.forEach((cb) => cb({})); }
  abort() { MockRecognition.abortCount++; this.listeners.end?.forEach((cb) => cb({})); }
  addEventListener(type: string, cb: (event: unknown) => void) { (this.listeners[type] ??= []).push(cb); }
  fireResult(event: unknown) { this.listeners.result?.forEach((cb) => cb(event)); }
}

it("whiteboard dictation does not duplicate repeated interim results", async () => {
  MockRecognition.instances = [];
  MockRecognition.stopCount = 0;
  vi.stubGlobal("SpeechRecognition", MockRecognition);
  render(<WhiteboardPanel threadId="thread-1" persistenceKey="board-1" />);
  fireEvent.click(await screen.findByRole("button", { name: "Dictate" }));
  const instance = MockRecognition.instances[MockRecognition.instances.length - 1];
  const event = { results: [{ isFinal: false, 0: { transcript: "what" } }], resultIndex: 0 };
  await act(async () => { instance.fireResult(event); instance.fireResult(event); });
  expect((document.querySelector(".whiteboard-ask-input") as HTMLTextAreaElement).value).toBe("what");
});

it("whiteboard Send stops dictation", async () => {
  MockRecognition.instances = [];
  MockRecognition.stopCount = 0;
  vi.stubGlobal("SpeechRecognition", MockRecognition);
  render(<WhiteboardPanel threadId="thread-1" persistenceKey="board-1" />);
  fireEvent.click(await screen.findByRole("button", { name: "Dictate" }));
  expect(screen.getByRole("button", { name: "Stop listening" })).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Send message" }));
  expect(await screen.findByRole("button", { name: "Dictate" })).toBeTruthy();
  expect(MockRecognition.stopCount).toBeGreaterThan(0);
});

it("speech recognised after dictation stops does not refill the question", async () => {
  vi.stubGlobal("SpeechRecognition", MockRecognition);
  render(<WhiteboardPanel threadId="thread-1" persistenceKey="board-1" />);
  fireEvent.click(await screen.findByRole("button", { name: "Dictate" }));
  const instance = MockRecognition.instances.at(-1)!;
  fireEvent.click(screen.getByRole("button", { name: "Stop listening" }));
  await act(async () => { instance.fireResult({ results: [{ isFinal: true, 0: { transcript: "late words" } }], resultIndex: 0 }); });
  expect((document.querySelector(".whiteboard-ask-input") as HTMLTextAreaElement).value).toBe("");
});

it("uses no persistence key when the panel is incognito", async () => {
  render(<WhiteboardPanel threadId="incognito-thread" persistenceKey={undefined} />);
  expect(mocks.boardKey).toBe(undefined);
});

afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.clearAllMocks(); mocks.threadId = "thread-1"; });

it("does not send an export after cancellation", async () => {
  let finish!: (value: unknown) => void;
  mocks.exportSelection.mockReturnValue(new Promise((resolve) => { finish = resolve; }));
  render(<WhiteboardPanel threadId="thread-1" persistenceKey="board-1" />);
  fireEvent.click(await screen.findByRole("button", { name: "Send message" }));
  fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
  await act(async () => { finish({ file: new File([], "board.png"), texts: [] }); });
  expect(mocks.uploadAttachment).not.toHaveBeenCalled();
  expect(mocks.append).not.toHaveBeenCalled();
});

it("discards an upload if the selected conversation changes", async () => {
  let finish!: (value: unknown) => void;
  const attachment = { id: "upload" };
  mocks.exportSelection.mockResolvedValue({ file: new File([], "board.png"), texts: [] });
  mocks.uploadAttachment.mockReturnValue(new Promise((resolve) => { finish = resolve; }));
  mocks.remove.mockResolvedValue(undefined);
  render(<WhiteboardPanel threadId="thread-1" persistenceKey="board-1" />);
  fireEvent.click(await screen.findByRole("button", { name: "Send message" }));
  await act(async () => {});
  mocks.threadId = "thread-2";
  await act(async () => { finish(attachment); });
  expect(mocks.append).not.toHaveBeenCalled();
  expect(mocks.remove).toHaveBeenCalledWith(attachment);
});

it("shows an upload failure and allows retrying the selection", async () => {
  mocks.exportSelection.mockResolvedValue({ file: new File([], "board.png"), texts: [] });
  mocks.uploadAttachment.mockRejectedValue(new Error("Upload failed. Check your connection."));
  render(<WhiteboardPanel threadId="thread-1" persistenceKey="board-1" />);
  const form = (await screen.findByRole("button", { name: "Send message" })).closest("form")!;
  fireEvent.submit(form);
  expect((await screen.findByRole("alert")).textContent).toContain("Check your connection and try again.");
  expect((screen.getByRole("button", { name: "Send message" }) as HTMLButtonElement).disabled).toBe(false);
  expect(mocks.append).not.toHaveBeenCalled();
});


it("whiteboard dictation preserves text typed while listening", async () => {
  MockRecognition.instances = [];
  MockRecognition.stopCount = 0;
  vi.stubGlobal("SpeechRecognition", MockRecognition);
  render(<WhiteboardPanel threadId="thread-1" persistenceKey="board-1" />);
  fireEvent.click(await screen.findByRole("button", { name: "Dictate" }));
  const input = document.querySelector(".whiteboard-ask-input") as HTMLTextAreaElement;
  fireEvent.change(input, { target: { value: "typed while listening" } });
  const instance = MockRecognition.instances[MockRecognition.instances.length - 1];
  await act(async () => { instance.fireResult({ results: [{ isFinal: false, 0: { transcript: "spoken" } }], resultIndex: 0 }); });
  expect(input.value).toContain("typed while listening");
  expect(input.value).toContain("spoken");
});

it("opens an existing legacy board only on request and keeps it out of chat", async () => {
  vi.stubGlobal("indexedDB", { databases: vi.fn().mockResolvedValue([{ name: "TLDRAW_DOCUMENT_v2tutor-whiteboard" }]) });
  render(<WhiteboardPanel threadId="thread-1" persistenceKey="board-1" />);
  expect(mocks.boardKey).toBe("board-1");
  fireEvent.click(await screen.findByRole("button", { name: "Open previous local whiteboard" }));
  expect(mocks.boardKey).toBe("tutor-whiteboard");
  expect(screen.queryByRole("button", { name: "Send message" })).toBeNull();
  expect(mocks.append).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "Return to chat whiteboard" }));
  expect(mocks.boardKey).toBe("board-1");
});

it("does not offer a previous board when none exists", async () => {
  vi.stubGlobal("indexedDB", { databases: vi.fn().mockResolvedValue([]) });
  render(<WhiteboardPanel threadId="thread-1" persistenceKey="board-1" />);
  await act(async () => {});
  expect(screen.queryByRole("button", { name: "Open previous local whiteboard" })).toBeNull();
});

it("finds the previous board from tldraw's index when database listing is unavailable", async () => {
  vi.stubGlobal("indexedDB", {});
  localStorage.setItem("TLDRAW_DB_NAME_INDEX_v2", JSON.stringify(["TLDRAW_DOCUMENT_v2tutor-whiteboard"]));
  render(<WhiteboardPanel threadId="thread-1" persistenceKey="board-1" />);
  expect(await screen.findByRole("button", { name: "Open previous local whiteboard" })).toBeTruthy();
  localStorage.clear();
});

it("cancels a pending selection when opening the previous board", async () => {
  vi.stubGlobal("indexedDB", { databases: vi.fn().mockResolvedValue([{ name: "TLDRAW_DOCUMENT_v2tutor-whiteboard" }]) });
  let finish!: (value: unknown) => void;
  mocks.exportSelection.mockReturnValue(new Promise((resolve) => { finish = resolve; }));
  render(<WhiteboardPanel threadId="thread-1" persistenceKey="board-1" />);
  fireEvent.click(await screen.findByRole("button", { name: "Send message" }));
  fireEvent.click(await screen.findByRole("button", { name: "Open previous local whiteboard" }));
  await act(async () => { finish({ file: new File([], "board.png"), texts: [] }); });
  expect(mocks.uploadAttachment).not.toHaveBeenCalled();
  expect(mocks.append).not.toHaveBeenCalled();
});
