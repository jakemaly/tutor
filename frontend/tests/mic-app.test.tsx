// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import App from "../src/App";

const ended = vi.fn();
class MockSpeechRecognition extends EventTarget {
  start() { this.dispatchEvent(new Event("start")); }
  stop() { ended(); this.dispatchEvent(new Event("end")); }
  abort() { this.stop(); }
}

beforeEach(() => {
  ended.mockClear();
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  vi.stubGlobal("matchMedia", (query: string) => ({ matches: false, media: query, addEventListener() {}, removeEventListener() {} }));
  vi.stubGlobal("SpeechRecognition", MockSpeechRecognition);
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => String(input) === "/api/threads"
    ? Response.json({ threads: [{ remoteId: "11111111-1111-4111-8111-111111111111", title: "Saved chat", status: "regular", lastMessageAt: "2026-12-31T00:00:00Z" }] })
    : new Response("{}")));
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

const click = async (name: string) => fireEvent.click((await screen.findAllByRole("button", { name })).at(-1)!);

it.each([
  ["Stop listening", ["Stop listening"]],
  ["header New chat", ["New chat"]],
  ["sidebar New chat", ["Toggle conversation list", "New chat"]],
  ["opening a saved chat", ["Toggle conversation list", "Saved chat"]],
  ["Incognito", ["Incognito"]],
  ["Whiteboard mode", ["Whiteboard mode"]],
])("%s ends dictation", async (_name, buttons) => {
  render(<App />);
  expect(screen.queryByRole("button", { name: "Stop listening" })).toBeNull();
  await click("Dictate");
  await screen.findByRole("button", { name: "Stop listening" });
  expect(screen.queryByRole("button", { name: "Dictate" })).toBeNull();
  for (const button of buttons) await click(button);
  await waitFor(() => expect(ended).toHaveBeenCalled());
  await waitFor(() => expect(screen.queryByRole("button", { name: "Stop listening" })).toBeNull());
});

it("hides the mic where speech recognition is unsupported", async () => {
  vi.stubGlobal("SpeechRecognition", undefined);
  render(<App />);
  await screen.findByLabelText("Message Tutor");
  expect(screen.queryByRole("button", { name: "Dictate" })).toBeNull();
});

it("explains how to continue when the browser blocks the microphone", async () => {
  vi.spyOn(console, "error").mockImplementation(() => {});
  vi.stubGlobal("SpeechRecognition", class extends MockSpeechRecognition {
    start() { this.dispatchEvent(Object.assign(new Event("error"), { error: "not-allowed" })); this.dispatchEvent(new Event("end")); }
  });
  render(<App />);
  await click("Dictate");
  await screen.findByText("Could not start voice input.");
  await click("Dismiss");
  expect(screen.queryByText("Could not start voice input.")).toBeNull();
});
