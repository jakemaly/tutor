import type { ComponentProps } from "react";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

const state = vi.hoisted(() => ({ message: { isLast: true }, thread: { isRunning: false }, send: vi.fn() }));
vi.mock("@assistant-ui/react", () => ({
  useAuiState: (selector: (value: typeof state) => unknown) => selector(state),
  ThreadPrimitive: { Suggestion: ({ prompt, send, children }: { prompt: string; send: boolean; children: React.ReactNode }) => <button onClick={() => state.send(prompt, send)}>{children}</button> },
}));
vi.mock("@/lib/chat-limits", () => ({ useDailyLimitReached: () => false }));
import { FollowupSuggestions } from "./followup-suggestions";

afterEach(() => { cleanup(); state.send.mockClear(); state.thread.isRunning = false; });

it("offers follow-up prompts that send the selected question after the reply finishes", () => {
  const props = { args: { prompts: ["Explain more", "Give an example"] } } as unknown as ComponentProps<typeof FollowupSuggestions>;
  const { rerender } = render(<FollowupSuggestions {...props} />);
  fireEvent.click(screen.getByRole("button", { name: "Explain more" }));
  expect(state.send).toHaveBeenCalledWith("Explain more", true);
  state.thread.isRunning = true;
  rerender(<FollowupSuggestions {...props} />);
  expect(screen.queryByRole("group", { name: "Suggested follow-ups" })).toBeNull();
});
