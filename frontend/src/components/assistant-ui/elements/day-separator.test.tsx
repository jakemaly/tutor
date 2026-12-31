import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, render } from "@testing-library/react";

const state = vi.hoisted(() => ({ message: { id: "", createdAt: new Date() }, thread: { messages: [] as { id: string; role: string; createdAt: Date }[] } }));
vi.mock("@assistant-ui/react", () => ({ useAuiState: (selector: (state: unknown) => unknown) => selector(state) }));

import { MessageDaySeparator } from "../../day-separator";

afterEach(cleanup);

describe("message day separators", () => {
  it("shows the first message of each day across system messages and updates when history changes", () => {
    const first = new Date(2024, 0, 1, 12);
    const next = new Date(2024, 0, 2, 12);
    state.thread.messages = [
      { id: "one", role: "user", createdAt: first },
      { id: "system", role: "system", createdAt: next },
      { id: "two", role: "assistant", createdAt: first },
      { id: "three", role: "user", createdAt: next },
    ];
    state.message = { id: "two", createdAt: first };
    const { container, rerender } = render(<MessageDaySeparator />);
    expect(container.textContent).toBe("");
    state.message = { id: "three", createdAt: next };
    rerender(<MessageDaySeparator />);
    expect(container.textContent).toContain("2024");
    state.thread.messages = [{ id: "three", role: "user", createdAt: next }];
    rerender(<MessageDaySeparator />);
    expect(container.textContent).toContain("2024");
  });

  it("does not show a separator above the first message from today", () => {
    const now = new Date();
    state.thread.messages = [
      { id: "today", role: "user", createdAt: now },
      { id: "today-two", role: "assistant", createdAt: new Date(now.getTime() + 60_000) },
    ];
    state.message = { id: "today", createdAt: now };
    const { container, rerender } = render(<MessageDaySeparator />);
    expect(container.textContent).toBe("");
    state.message = { id: "today-two", createdAt: new Date(now.getTime() + 60_000) };
    rerender(<MessageDaySeparator />);
    expect(container.textContent).toBe("");
  });

  it("shows a separator for a first message from another day", () => {
    const past = new Date(2024, 0, 1, 12);
    state.thread.messages = [{ id: "past", role: "user", createdAt: past }];
    state.message = { id: "past", createdAt: past };
    const { container } = render(<MessageDaySeparator />);
    expect(container.textContent).toContain("2024");
  });
});
