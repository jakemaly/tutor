// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../src/App";
import { setWhiteboardOpen } from "../src/lib/ui-state";

beforeEach(() => {
  setWhiteboardOpen(false);
  if (!globalThis.ResizeObserver) {
    globalThis.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} } as typeof ResizeObserver;
  }
  if (!window.matchMedia) {
    window.matchMedia = ((query: string) => ({ matches: false, media: query, onchange: null, addListener() {}, removeListener() {}, addEventListener() {}, removeEventListener() {}, dispatchEvent: () => false })) as typeof window.matchMedia;
  }
  vi.stubGlobal("fetch", vi.fn(async () => new Response("{}", { status: 200 })));
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

describe("header whiteboard toggle", () => {
  it("is the only whiteboard button, in the header, and toggles from one place", async () => {
    render(<App />);
    const buttons = await screen.findAllByRole("button", { name: "Whiteboard mode" });
    expect(buttons).toHaveLength(1);
    expect(buttons[0].closest(".chat-controls")).not.toBeNull();
    expect(buttons[0].getAttribute("aria-pressed")).toBe("false");
    fireEvent.click(buttons[0]);
    await waitFor(() => expect(screen.getByRole("button", { name: "Whiteboard mode" }).getAttribute("aria-pressed")).toBe("true"));
    fireEvent.click(screen.getByRole("button", { name: "Whiteboard mode" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Whiteboard mode" }).getAttribute("aria-pressed")).toBe("false"));
  });

  it("home has no suggested starting prompts", async () => {
    render(<App />);
    await screen.findByLabelText("Message Tutor");
    expect(screen.queryByRole("group", { name: "Suggested starting points" })).toBeNull();
    for (const text of ["Check my reasoning on a problem", "Help me make a study plan", "Explain a concept step by step", "Quiz me on a topic"]) {
      expect(screen.queryByRole("button", { name: text })).toBeNull();
    }
  });
});
