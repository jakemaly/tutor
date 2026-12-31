// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, render } from "@testing-library/react";

const state = vi.hoisted(() => ({
  message: { id: "", createdAt: new Date() },
  thread: { messages: [] as { id: string; role: string; createdAt: Date }[] },
}));
vi.mock("@assistant-ui/react", () => ({
  useAuiState: (selector: (state: unknown) => unknown) => selector(state),
}));

import { MessageDaySeparator } from "../src/components/day-separator";
import { threadDateGroupLabel } from "../src/components/thread-date";

afterEach(cleanup);

describe("thread date groups", () => {
  const now = new Date(2026, 11, 31, 12, 0, 0);
  it("groups Today, Yesterday, Previous 7 days and Older", () => {
    expect(threadDateGroupLabel(new Date(2026, 11, 31, 9), now)).toBe("Today");
    expect(threadDateGroupLabel(new Date(2026, 11, 30, 9), now)).toBe("Yesterday");
    expect(threadDateGroupLabel(new Date(2026, 11, 28, 9), now)).toBe("Previous 7 days");
    expect(threadDateGroupLabel(new Date(2026, 11, 24, 9), now)).toBe("Previous 7 days");
    expect(threadDateGroupLabel(new Date(2026, 11, 23, 9), now)).toBe("Older");
    expect(threadDateGroupLabel(new Date(2026, 0, 1, 9), now)).toBe("Older");
    expect(threadDateGroupLabel(undefined, now)).toBe("Today");
  });
});

describe("message day separator", () => {
  it("is visible without hover and does not use hover expansion", () => {
    const first = new Date(2024, 0, 1, 12);
    state.thread.messages = [{ id: "one", role: "user", createdAt: first }];
    state.message = { id: "one", createdAt: first };
    const { container } = render(<MessageDaySeparator />);
    expect(container.textContent).toContain("2024");
    expect(container.innerHTML).not.toContain("max-h-0");
    expect(container.innerHTML).not.toContain("opacity-0");
    expect(container.innerHTML).not.toContain("group-hover");
  });
});
