// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../src/App";

class MockSpeechRecognition {
  static instances: MockSpeechRecognition[] = [];
  static stopCount = 0;
  static abortCount = 0;
  lang = "";
  continuous = false;
  interimResults = false;
  onresult: ((event: unknown) => void) | null = null;
  onerror: ((event: unknown) => void) | null = null;
  onend: (() => void) | null = null;
  listeners: Record<string, ((event: unknown) => void)[]> = {};
  constructor() { MockSpeechRecognition.instances.push(this); }
  start() { this.listeners.start?.forEach((cb) => cb({})); }
  stop() { MockSpeechRecognition.stopCount++; this.listeners.end?.forEach((cb) => cb({})); }
  abort() { MockSpeechRecognition.abortCount++; this.listeners.end?.forEach((cb) => cb({})); }
  addEventListener(type: string, cb: (event: unknown) => void) { (this.listeners[type] ??= []).push(cb); }
}

function installFetch() {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url === "/api/session") return new Response(null, { status: 204 });
    if (url === "/api/threads") return Response.json({ threads: [{ remoteId: "11111111-1111-4111-8111-111111111111", title: "Saved chat", status: "regular", lastMessageAt: "2026-12-31T00:00:00Z" }] });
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
  MockSpeechRecognition.instances = [];
  MockSpeechRecognition.stopCount = 0;
  MockSpeechRecognition.abortCount = 0;
  vi.stubGlobal("SpeechRecognition", MockSpeechRecognition);
  installFetch();
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

describe("mic", () => {
  it("shows only mic when idle and only stop while listening", async () => {
    render(<App />);
    expect(await screen.findByRole("button", { name: "Dictate" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Stop listening" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Dictate" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Stop listening" })).toBeTruthy());
    expect(screen.queryByRole("button", { name: "Dictate" })).toBeNull();
    expect(MockSpeechRecognition.instances).toHaveLength(1);
  });

  it("New chat stops dictation", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Dictate" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Stop listening" })).toBeTruthy());
    fireEvent.click(document.querySelector(".chat-controls .new-chat-button")!);
    await waitFor(() => expect(screen.getByRole("button", { name: "Dictate" })).toBeTruthy(), { timeout: 3000 });
    expect(screen.queryByRole("button", { name: "Stop listening" })).toBeNull();
    expect(MockSpeechRecognition.stopCount + MockSpeechRecognition.abortCount).toBeGreaterThan(0);
  });

  it("sidebar New chat stops dictation", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Dictate" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Stop listening" })).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Toggle conversation list" }));
    fireEvent.click(await screen.findByRole("button", { name: "New chat" }));
    await waitFor(() => expect(MockSpeechRecognition.stopCount + MockSpeechRecognition.abortCount).toBeGreaterThan(0), { timeout: 3000 });
    await waitFor(() => expect(screen.getByRole("button", { name: "Dictate" })).toBeTruthy(), { timeout: 3000 });
  });

  it("selecting a saved chat stops dictation", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Dictate" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Stop listening" })).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Toggle conversation list" }));
    fireEvent.click(await screen.findByRole("button", { name: "Saved chat" }));
    await waitFor(() => expect(MockSpeechRecognition.stopCount + MockSpeechRecognition.abortCount).toBeGreaterThan(0), { timeout: 3000 });
    await waitFor(() => expect(screen.getByRole("button", { name: "Dictate" })).toBeTruthy(), { timeout: 3000 });
  });

  it("Whiteboard toggle stops dictation", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Dictate" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Stop listening" })).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Whiteboard mode" }));
    await waitFor(() => expect(MockSpeechRecognition.stopCount + MockSpeechRecognition.abortCount).toBeGreaterThan(0), { timeout: 3000 });
  });
});
