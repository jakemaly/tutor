// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { readFileSync } from "node:fs";
import App from "../src/App";
import { setIncognito, setWhiteboardOpen } from "../src/lib/ui-state";

const SAVED_ID = "11111111-1111-4111-8111-111111111111";
let chatBodies: unknown[] = [];
let threadCreates: string[] = [];

vi.mock("../src/components/whiteboard/whiteboard-panel", async () => {
  const React = await import("react");
  return {
    default: ({ threadId }: { threadId: string }) =>
      React.createElement("div", { "data-testid": "whiteboard-panel", "data-thread-id": threadId }, "mock board"),
  };
});

function installFetch() {
  chatBodies = [];
  threadCreates = [];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? "GET";
    if (url === "/api/session") return new Response(null, { status: 204 });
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
    if (url.endsWith("/history") && method === "PATCH") return new Response(null, { status: 204 });
    if (url.startsWith("/api/threads/") && method === "PATCH") return new Response(null, { status: 204 });
    if (url.startsWith("/api/threads/") && method === "DELETE") return new Response(null, { status: 204 });
    if (url === "/api/chat") {
      chatBodies.push(JSON.parse(String(init?.body)));
      return new Response('0:"hello reply"\n', { status: 200, headers: { "x-vercel-ai-data-stream": "v1" } });
    }
    return new Response("{}", { status: 200 });
  }));
}

beforeEach(() => {
  setIncognito(false);
  setWhiteboardOpen(false);
  if (!globalThis.ResizeObserver) {
    globalThis.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} } as typeof ResizeObserver;
  }
  if (!window.matchMedia) {
    window.matchMedia = ((query: string) => ({ matches: false, media: query, onchange: null, addListener() {}, removeListener() {}, addEventListener() {}, removeEventListener() {}, dispatchEvent: () => false })) as typeof window.matchMedia;
  }
  installFetch();
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

async function sendText(text: string) {
  const input = await screen.findByLabelText("Message Tutor");
  fireEvent.change(input, { target: { value: text } });
  fireEvent.click(screen.getByRole("button", { name: "Send message" }));
}

describe("incognito fixes", () => {
  it("D header New in incognito starts a new saved chat, not the old one", async () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Toggle conversation list" }));
    fireEvent.click(await screen.findByRole("button", { name: "Saved chat" }));
    await waitFor(() => expect(screen.queryByText(/Incognito: not saved/)).toBeNull());
    fireEvent.click(screen.getByRole("button", { name: "Incognito" }));
    expect(await screen.findByText(/Incognito: not saved/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Toggle conversation list" }));
    fireEvent.click(document.querySelector(".chat-controls .new-chat-button")!);
    await waitFor(() => expect(screen.queryByText(/Incognito: not saved/)).toBeNull());
    await sendText("after header new");
    await waitFor(() => expect(chatBodies).toHaveLength(1));
    expect(chatBodies[0]).toMatchObject({ thread_id: expect.any(String) });
    expect((chatBodies[0] as { thread_id: string }).thread_id).not.toBe(SAVED_ID);
  });

  it("F incognito request carries no thread id", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Incognito" }));
    expect(await screen.findByText(/Incognito: not saved/)).toBeTruthy();
    await sendText("hello incognito");
    await waitFor(() => expect(chatBodies).toHaveLength(1));
    const body = chatBodies[0] as Record<string, unknown>;
    expect(body.incognito).toBe(true);
    expect(body.thread_id).toBeUndefined();
    expect(body.threadId).toBeUndefined();
  });

  it("B Archived chats click does not leave incognito", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Incognito" }));
    expect(await screen.findByText(/Incognito: not saved/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Toggle conversation list" }));
    fireEvent.click(await screen.findByRole("button", { name: "Archived chats" }));
    expect(screen.getByText(/Incognito: not saved/)).toBeTruthy();
  });

  it("G banner is outside workspace, directly under header", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Incognito" }));
    expect(await screen.findByText(/Incognito: not saved/)).toBeTruthy();
    const workspace = document.querySelector(".workspace")!;
    const banner = document.querySelector(".incognito-banner")!;
    expect(workspace.contains(banner)).toBe(false);
    expect(banner.compareDocumentPosition(workspace) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("A incognito whiteboard panel does not use literal threadId", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Incognito" }));
    expect(await screen.findByText(/Incognito: not saved/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Whiteboard mode" }));
    const panels = await screen.findAllByTestId("whiteboard-panel");
    expect(panels.length).toBeGreaterThan(0);
    for (const panel of panels) expect(panel.getAttribute("data-thread-id")).not.toBe("incognito");
  });

  it("E saved whiteboard stays mounted hidden in incognito", async () => {
    render(<App />);
    await screen.findByLabelText("Message Tutor");
    fireEvent.click(await screen.findByRole("button", { name: "Whiteboard mode", exact: true }));
    expect(await screen.findByTestId("whiteboard-panel")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Incognito" }));
    expect(await screen.findByText(/Incognito: not saved/)).toBeTruthy();
    const panels = screen.getAllByTestId("whiteboard-panel");
    expect(panels.length).toBeGreaterThanOrEqual(2);
    const hidden = panels.some((panel) => {
      let el: HTMLElement | null = panel;
      while (el && el !== document.body) {
        if (el.hasAttribute("hidden")) return true;
        el = el.parentElement;
      }
      return false;
    });
    expect(hidden).toBe(true);
  });
});

describe("composer centering", () => {
  it("H composer input is 40px tall with centred line", () => {
    const css = readFileSync("src/styles.css", "utf8");
    const match = css.match(/\.aui-composer-input\s*\{([^}]*)\}/);
    expect(match).toBeTruthy();
    expect(match![1]).toMatch(/line-height:\s*1\.2\s*;/);
    expect(match![1]).toMatch(/padding-block:\s*11px\s*;/);
  });
});
