// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../src/App";

const SAVED_ID = "11111111-1111-4111-8111-111111111111";
let threadCreates: string[] = [];
let historyPatches: string[] = [];
let titlePatches: string[] = [];
let chatBodies: unknown[] = [];
let chatGate: Promise<void> | null = null;
let releaseChat: (() => void) | null = null;
let sessionGate: Promise<void> | null = null;
let releaseSession: (() => void) | null = null;

function installFetch() {
  threadCreates = [];
  historyPatches = [];
  titlePatches = [];
  chatBodies = [];
  chatGate = null;
  releaseChat = null;
  sessionGate = null;
  releaseSession = null;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? "GET";
    if (url === "/api/session") { if (sessionGate) await sessionGate; return new Response(null, { status: 204 }); }
    if (url === "/api/threads" && method === "GET") {
      return Response.json({ threads: [{ remoteId: SAVED_ID, title: "Saved chat", status: "regular", lastMessageAt: "2026-12-31T00:00:00Z" }] });
    }
    if (url === "/api/threads" && method === "POST") {
      const body = JSON.parse(String(init?.body));
      threadCreates.push(String(body.id));
      return Response.json({ remoteId: "22222222-2222-4222-8222-222222222222" }, { status: 201 });
    }
    if (url === `/api/threads/${SAVED_ID}/history` && method === "GET") {
      return Response.json({ messages: [{ parentId: null, message: { id: "saved-1", role: "user", content: [{ type: "text", text: "saved hello" }], createdAt: "2026-12-31T00:00:00Z" } }] });
    }
    if (url.endsWith("/history") && method === "PATCH") {
      historyPatches.push(url);
      return new Response(null, { status: 204 });
    }
    if (url.startsWith("/api/threads/") && method === "PATCH") {
      titlePatches.push(url);
      return new Response(null, { status: 204 });
    }
    if (url === "/api/chat") {
      chatBodies.push(JSON.parse(String(init?.body)));
      if (chatGate) await chatGate;
      return new Response('0:"hello reply"\n', { status: 200, headers: { "x-vercel-ai-data-stream": "v1" } });
    }
    return new Response("{}", { status: 200 });
  }));
}

beforeEach(() => {
  if (!globalThis.ResizeObserver) {
    globalThis.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} } as typeof ResizeObserver;
  }
  if (!window.matchMedia) {
    window.matchMedia = ((query: string) => ({ matches: false, media: query, onchange: null, addListener() {}, removeListener() {}, addEventListener() {}, removeEventListener() {}, dispatchEvent: () => false })) as typeof window.matchMedia;
  }
  installFetch();
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

describe("incognito through App", () => {
  it("starting incognito shows banner and does not create a thread on click", async () => {
    render(<App />);
    await screen.findByRole("button", { name: "Incognito" });
    fireEvent.click(screen.getByRole("button", { name: "Incognito" }));
    expect(await screen.findByText(/Incognito: not saved/)).toBeTruthy();
    expect(threadCreates).toEqual([]);
  });

  it("opening a saved chat while in incognito leaves incognito", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Incognito" }));
    expect(await screen.findByText(/Incognito: not saved/)).toBeTruthy();
    const toggle = screen.getByRole("button", { name: "Toggle conversation list" });
    fireEvent.click(toggle);
    fireEvent.click(await screen.findByRole("button", { name: "Saved chat" }));
    await waitFor(() => expect(screen.queryByText(/Incognito: not saved/)).toBeNull());
  });

  async function enterIncognito() {
    fireEvent.click(await screen.findByRole("button", { name: "Incognito" }));
    expect(await screen.findByText(/Incognito: not saved/)).toBeTruthy();
  }

  async function sendText(text: string) {
    const input = await screen.findByLabelText("Message Tutor");
    fireEvent.change(input, { target: { value: text } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
  }

  it("sending in incognito does not create a thread and stays incognito", async () => {
    render(<App />);
    await enterIncognito();
    await sendText("hello incognito");
    await waitFor(() => expect(chatBodies).toHaveLength(1));
    expect(chatBodies[0]).toMatchObject({ incognito: true });
    expect(threadCreates).toEqual([]);
    expect(historyPatches).toEqual([]);
    expect(await screen.findByText(/hello reply/)).toBeTruthy();
    expect(titlePatches).toEqual([]);
    expect(screen.getByText(/Incognito: not saved/)).toBeTruthy();
  });

  it("opening saved chat shows its history and a follow-up is saved", async () => {
    render(<App />);
    await enterIncognito();
    fireEvent.click(screen.getByRole("button", { name: "Toggle conversation list" }));
    fireEvent.click(await screen.findByRole("button", { name: "Saved chat" }));
    await waitFor(() => expect(screen.queryByText(/Incognito: not saved/)).toBeNull());
    expect(await screen.findByText(/saved hello/)).toBeTruthy();
    await sendText("hello saved");
    await waitFor(() => expect(chatBodies).toHaveLength(1));
    expect(chatBodies[0]).toMatchObject({ thread_id: SAVED_ID });
    expect(threadCreates).toEqual([]);
  });

  it("leaving via Exit while reply is pending cancels it without creating a thread", async () => {
    render(<App />);
    await enterIncognito();
    chatGate = new Promise((resolve) => { releaseChat = resolve; });
    await sendText("pending incognito");
    await waitFor(() => expect(chatBodies).toHaveLength(1));
    fireEvent.click(screen.getByRole("button", { name: "Exit incognito" }));
    await waitFor(() => expect(screen.queryByText(/Incognito: not saved/)).toBeNull());
    releaseChat?.();
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(threadCreates).toEqual([]);
    expect(historyPatches).toEqual([]);
  });

  it("leaving via New while reply is pending cancels it without creating a thread", async () => {
    render(<App />);
    await enterIncognito();
    chatGate = new Promise((resolve) => { releaseChat = resolve; });
    await sendText("pending incognito new");
    await waitFor(() => expect(chatBodies).toHaveLength(1));
    fireEvent.click(document.querySelector(".chat-controls .new-chat-button")!);
    await waitFor(() => expect(screen.queryByText(/Incognito: not saved/)).toBeNull());
    releaseChat?.();
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(threadCreates).toEqual([]);
    expect(historyPatches).toEqual([]);
  });

  it("leaving via sidebar New while reply is pending cancels it", async () => {
    render(<App />);
    await enterIncognito();
    chatGate = new Promise((resolve) => { releaseChat = resolve; });
    await sendText("pending incognito sidebar");
    await waitFor(() => expect(chatBodies).toHaveLength(1));
    fireEvent.click(screen.getByRole("button", { name: "Toggle conversation list" }));
    fireEvent.click(await screen.findByRole("button", { name: "New chat" }));
    await waitFor(() => expect(screen.queryByText(/Incognito: not saved/)).toBeNull());
    releaseChat?.();
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(threadCreates).toEqual([]);
  });

  it("empty incognito Exit leaves incognito", async () => {
    render(<App />);
    await enterIncognito();
    fireEvent.click(screen.getByRole("button", { name: "Exit incognito" }));
    await waitFor(() => expect(screen.queryByText(/Incognito: not saved/)).toBeNull());
    expect(threadCreates).toEqual([]);
  });

  it("empty incognito header New leaves incognito", async () => {
    render(<App />);
    await enterIncognito();
    fireEvent.click(document.querySelector(".chat-controls .new-chat-button")!);
    await waitFor(() => expect(screen.queryByText(/Incognito: not saved/)).toBeNull());
    expect(threadCreates).toEqual([]);
  });

  it("clicking Incognito again while reply is pending cancels and stays incognito", async () => {
    render(<App />);
    await enterIncognito();
    chatGate = new Promise((resolve) => { releaseChat = resolve; });
    await sendText("pending incognito again");
    await waitFor(() => expect(chatBodies).toHaveLength(1));
    fireEvent.click(screen.getByRole("button", { name: "Incognito" }));
    await waitFor(() => expect(screen.getByText(/Incognito: not saved/)).toBeTruthy());
    releaseChat?.();
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(threadCreates).toEqual([]);
    expect(historyPatches).toEqual([]);
    expect(screen.queryByText(/hello reply/)).toBeNull();
  });

  it("incognito is not listed in sidebar after leaving", async () => {
    render(<App />);
    await enterIncognito();
    fireEvent.click(screen.getByRole("button", { name: "Toggle conversation list" }));
    expect(screen.queryByRole("button", { name: "New Chat" })).toBeNull();
    expect(await screen.findByRole("button", { name: "New chat" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Saved chat" }));
    await waitFor(() => expect(screen.queryByText(/Incognito: not saved/)).toBeNull());
  });

  it("saved chat reply is not cancelled by New chat", async () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Toggle conversation list" }));
    fireEvent.click(await screen.findByRole("button", { name: "Saved chat" }));
    await waitFor(() => expect(screen.queryByText(/Incognito: not saved/)).toBeNull());
    chatGate = new Promise((resolve) => { releaseChat = resolve; });
    await sendText("saved pending");
    await waitFor(() => expect(chatBodies).toHaveLength(1));
    fireEvent.click(screen.getByRole("button", { name: "Toggle conversation list" }));
    fireEvent.click(document.querySelector(".chat-controls .new-chat-button")!);
    releaseChat?.();
    expect(await screen.findByText(/hello reply/)).toBeTruthy();
  });

  it("clicking already open saved chat does not cancel reply", async () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Toggle conversation list" }));
    fireEvent.click(await screen.findByRole("button", { name: "Saved chat" }));
    await waitFor(() => expect(screen.queryByText(/Incognito: not saved/)).toBeNull());
    chatGate = new Promise((resolve) => { releaseChat = resolve; });
    await sendText("already open pending");
    await waitFor(() => expect(chatBodies).toHaveLength(1));
    fireEvent.click(screen.getByRole("button", { name: "Toggle conversation list" }));
    fireEvent.click(screen.getByRole("button", { name: "Toggle conversation list" }));
    fireEvent.click(await screen.findByRole("button", { name: /Saved chat/ }));
    releaseChat?.();
    expect(await screen.findByText(/hello reply/)).toBeTruthy();
  });

  it("send uses requesting thread even if incognito is clicked during slow session", async () => {
    render(<App />);
    const input = await screen.findByLabelText("Message Tutor");
    sessionGate = new Promise((resolve) => { releaseSession = resolve; });
    fireEvent.change(input, { target: { value: "slow session" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    await new Promise((resolve) => setTimeout(resolve, 20));
    fireEvent.click(screen.getByRole("button", { name: "Incognito" }));
    releaseSession?.();
    await waitFor(() => expect(chatBodies).toHaveLength(1));
    expect(chatBodies[0]).toMatchObject({ thread_id: expect.any(String) });
    expect(chatBodies[0]).not.toMatchObject({ incognito: true });
  });

  it("editing a message in incognito stays incognito", async () => {
    render(<App />);
    await enterIncognito();
    await sendText("edit me please");
    await waitFor(() => expect(chatBodies).toHaveLength(1));
    fireEvent.click(await screen.findByRole("button", { name: "Edit message" }));
    const editInput = await screen.findByLabelText("Edit message");
    fireEvent.change(editInput, { target: { value: "edited incognito" } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(chatBodies).toHaveLength(2));
    expect(chatBodies[1]).toMatchObject({ incognito: true });
    expect(threadCreates).toEqual([]);
    expect(screen.getByText(/Incognito: not saved/)).toBeTruthy();
  });

  it("regenerating in incognito stays incognito", async () => {
    render(<App />);
    await enterIncognito();
    await sendText("regenerate please");
    await waitFor(() => expect(chatBodies).toHaveLength(1));
    expect(await screen.findByText(/hello reply/)).toBeTruthy();
    fireEvent.click(await screen.findByRole("button", { name: /Regenerate/ }));
    await waitFor(() => expect(chatBodies).toHaveLength(2));
    expect(threadCreates).toEqual([]);
    expect(screen.getByText(/Incognito: not saved/)).toBeTruthy();
  });
});
