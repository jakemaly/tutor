// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../src/App";

beforeEach(() => {
  if (!globalThis.ResizeObserver) {
    globalThis.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} } as typeof ResizeObserver;
  }
  if (!window.matchMedia) {
    window.matchMedia = ((query: string) => ({ matches: false, media: query, onchange: null, addListener() {}, removeListener() {}, addEventListener() {}, removeEventListener() {}, dispatchEvent: () => false })) as typeof window.matchMedia;
  }
  vi.stubGlobal("fetch", vi.fn(async () => new Response(null, { status: 204 })));
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

describe("composer layout order", () => {
  it("puts attach before input and mic/send after, with whiteboard only in the header", async () => {
    render(<App />);
    const input = await screen.findByLabelText("Message Tutor");
    const attach = screen.getByRole("button", { name: "Attach a PDF or image" });
    const whiteboard = screen.getByRole("button", { name: "Whiteboard mode" });
    const send = screen.getByRole("button", { name: "Send message" });
    expect(attach.compareDocumentPosition(input) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(whiteboard.closest(".chat-controls")).not.toBeNull();
    expect(whiteboard.compareDocumentPosition(input) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(input.compareDocumentPosition(send) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });
});
