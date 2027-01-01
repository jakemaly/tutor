// @vitest-environment jsdom
import { cleanup, configure, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import App from "../src/App";
import { setIncognito } from "../src/lib/ui-state";

vi.mock("../src/components/whiteboard/whiteboard-panel", () => ({
  default: ({ persistenceKey }: { persistenceKey?: string }) => <div data-testid="board">{persistenceKey ?? "unsaved"}</div>,
}));

configure({ asyncUtilTimeout: 4000 });
vi.setConfig({ testTimeout: 15_000 });

const SAVED_ID = "11111111-1111-4111-8111-111111111111";
const NEW_ID = "22222222-2222-4222-8222-222222222222";
let writes: string[] = [];
let chatBodies: Record<string, unknown>[] = [];
let chatGate: Promise<void> | undefined;
let sessionGate: Promise<void> | undefined;

beforeEach(() => {
  setIncognito(false);
  localStorage.clear();
  sessionStorage.clear();
  writes = [];
  chatBodies = [];
  chatGate = sessionGate = undefined;
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  vi.stubGlobal("matchMedia", (query: string) => ({ matches: false, media: query, addEventListener() {}, removeEventListener() {} }));
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? "GET";
    if (url.startsWith("/api/threads") && method !== "GET") writes.push(`${method} ${url}`);
    if (url === "/api/session") { await sessionGate; return new Response(null, { status: 204 }); }
    if (url === "/api/threads" && method === "GET") return Response.json({ threads: [{ remoteId: SAVED_ID, title: "Saved chat", status: "regular", lastMessageAt: "2026-12-31T00:00:00Z" }] });
    if (url === "/api/threads") return Response.json({ remoteId: NEW_ID }, { status: 201 });
    if (url.endsWith("/history") && method === "GET") return Response.json({ messages: [{ parentId: null, message: { id: "saved-1", role: "user", content: [{ type: "text", text: "saved hello" }], createdAt: "2026-12-31T00:00:00Z" } }] });
    if (url === "/api/chat") {
      chatBodies.push(JSON.parse(String(init?.body)));
      await chatGate;
      return new Response('0:"hello reply"\n', { headers: { "x-vercel-ai-data-stream": "v1" } });
    }
    return new Response(null, { status: 204 });
  }));
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

const click = async (name: string | RegExp) => fireEvent.click((await screen.findAllByRole("button", { name })).at(-1)!);
const openSaved = async () => {
  await click("Toggle conversation list");
  await click(/Saved chat/);
  await click("Toggle conversation list");
  await screen.findByText(/saved hello/);
};
const enterIncognito = async () => { await click("Incognito"); await screen.findByText(/Incognito: not saved/); };
const settle = () => new Promise((resolve) => setTimeout(resolve, 50));
function gate() {
  let release!: () => void;
  return { promise: new Promise<void>((resolve) => { release = resolve; }), release };
}
async function send(text: string, count = 1) {
  fireEvent.change(await screen.findByLabelText("Message Tutor"), { target: { value: text } });
  await click("Send message");
  await waitFor(() => expect(chatBodies).toHaveLength(count));
}

it("sending, editing and regenerating in incognito save nothing", async () => {
  render(<App />);
  await openSaved();
  await enterIncognito();
  await send("secret text");
  await screen.findByText(/hello reply/);
  await click(/Regenerate/);
  await waitFor(() => expect(chatBodies).toHaveLength(2));
  await click("Edit message");
  fireEvent.change(await screen.findByLabelText("Edit message"), { target: { value: "edited secret" } });
  await click("Save");
  await waitFor(() => expect(chatBodies).toHaveLength(3));
  await settle();
  for (const body of chatBodies) {
    expect(body.incognito).toBe(true);
    expect(body).not.toHaveProperty("thread_id");
    expect(body).not.toHaveProperty("threadId");
    expect(JSON.stringify(body.messages)).not.toContain("saved hello");
  }
  expect(writes).toEqual([]);
  expect(JSON.stringify({ ...localStorage, ...sessionStorage })).not.toMatch(/secret|hello reply/);
  await click("Toggle conversation list");
  await click("Archived chats");
  expect(screen.getByText(/Incognito: not saved/)).toBeTruthy();
  expect(screen.getByRole("button", { name: "Saved chat" })).toBeTruthy();
  expect(screen.queryByRole("button", { name: "New Chat" })).toBeNull();
});

it.each([
  ["Exit", ["Exit incognito"], SAVED_ID],
  ["header New chat", ["New chat"], NEW_ID],
  ["sidebar New chat", ["Toggle conversation list", "New chat"], NEW_ID],
  ["a saved chat", ["Toggle conversation list", "Saved chat"], SAVED_ID],
])("leaving by %s drops a pending reply, then saves the next message", async (_name, buttons, threadId) => {
  render(<App />);
  await openSaved();
  await enterIncognito();
  const reply = gate();
  chatGate = reply.promise;
  await send("pending");
  for (const button of buttons) await click(button);
  await waitFor(() => expect(screen.queryByText(/Incognito: not saved/)).toBeNull());
  reply.release();
  await settle();
  expect(writes).toEqual([]);
  expect(screen.queryByText("pending")).toBeNull();
  expect(screen.queryByText(/hello reply/)).toBeNull();
  await send("saved", 2);
  expect(chatBodies[1]).toMatchObject({ thread_id: threadId });
  expect(chatBodies[1]).not.toHaveProperty("incognito");
  await screen.findByText(/hello reply/);
  await waitFor(() => expect(writes).toContain(`PATCH /api/threads/${threadId}/history`));
  await settle();
});

it("pressing Incognito again starts over", async () => {
  render(<App />);
  await enterIncognito();
  const reply = gate();
  chatGate = reply.promise;
  await send("pending");
  await click("Incognito");
  reply.release();
  await settle();
  expect(writes).toEqual([]);
  expect(screen.queryByText("pending")).toBeNull();
  expect(screen.queryByText(/hello reply/)).toBeNull();
  expect(screen.getByText(/Incognito: not saved/)).toBeTruthy();
});

it.each([
  ["incognito", enterIncognito, () => click("Exit incognito")],
  ["a new chat", () => click("New chat"), openSaved],
  ["reopening the same chat", openSaved, async () => {}],
])("a saved reply survives %s", async (_name, leave, comeBack) => {
  render(<App />);
  await openSaved();
  const reply = gate();
  chatGate = reply.promise;
  await send("saved pending");
  await leave();
  reply.release();
  await settle();
  expect(chatBodies[0]).toMatchObject({ thread_id: SAVED_ID });
  expect(writes.filter((write) => write.startsWith("DELETE"))).toEqual([]);
  await comeBack();
  expect(await screen.findByText(/hello reply/)).toBeTruthy();
  expect(screen.getByText(/saved hello/)).toBeTruthy();
});

it("a send waiting on the session stays in its own chat when Incognito is pressed", async () => {
  render(<App />);
  await screen.findByLabelText("Message Tutor");
  const session = gate();
  sessionGate = session.promise;
  fireEvent.change(screen.getByLabelText("Message Tutor"), { target: { value: "slow session" } });
  await click("Send message");
  await settle();
  await click("Incognito");
  session.release();
  await waitFor(() => expect(chatBodies).toHaveLength(1));
  expect(chatBodies[0]).toMatchObject({ thread_id: NEW_ID });
  expect(chatBodies[0]).not.toHaveProperty("incognito");
  await waitFor(() => expect(writes).toContain(`PATCH /api/threads/${NEW_ID}/history`));
  await settle();
});

it("the incognito whiteboard has no saved key, lasts until exit and keeps the saved board mounted", async () => {
  render(<App />);
  await openSaved();
  await click("Whiteboard mode");
  const savedBoard = await screen.findByText(`tutor-whiteboard-${SAVED_ID}`);
  writes = [];
  await enterIncognito();
  const privateBoard = await screen.findByText("unsaved");
  expect(writes).toEqual([]);
  expect(savedBoard.isConnected).toBe(true);
  expect(savedBoard.closest("[hidden]")).not.toBeNull();
  await click("Whiteboard mode");
  expect(privateBoard.isConnected).toBe(true);
  await click("Whiteboard mode");
  await click("Exit incognito");
  expect(privateBoard.isConnected).toBe(false);
  expect(screen.getAllByTestId("board")).toEqual([savedBoard]);
  expect(savedBoard.closest("[hidden]")).toBeNull();
});
