// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../src/App";

class MockSpeechRecognition {
  static instances: MockSpeechRecognition[] = [];
  lang = "";
  continuous = false;
  interimResults = false;
  onresult: ((event: unknown) => void) | null = null;
  onerror: ((event: unknown) => void) | null = null;
  onend: (() => void) | null = null;
  constructor() { MockSpeechRecognition.instances.push(this); }
  start() { this.onend?.(); }
  stop() {}
  abort() {}
  addEventListener() {}
}

function installFetch() {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (url === "/api/session") return new Response(null, { status: 204 });
    if (url === "/api/threads") return Response.json({ threads: [] });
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
});
