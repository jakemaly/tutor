import { cleanup, render } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

const state = vi.hoisted(() => ({ message: {}, thread: { messages: [] as { createdAt: Date }[] } }));
vi.mock("@assistant-ui/react", () => ({ useAuiState: (selector: (state: unknown) => unknown) => selector(state) }));

import { MessageDaySeparator } from "../../day-separator";

afterEach(cleanup);

it("marks each new day, and the first message only when it is not from today", () => {
  const separatorAt = (index: number, ...dates: Date[]) => {
    state.thread.messages = dates.map((createdAt) => ({ createdAt }));
    state.message = { index, createdAt: dates[index] };
    return render(<MessageDaySeparator />).container.textContent;
  };
  const first = new Date(2024, 0, 1, 12);
  const next = new Date(2024, 0, 2, 12);
  expect(separatorAt(0, first, first)).toContain("2024");
  expect(separatorAt(1, first, first)).toBe("");
  expect(separatorAt(1, first, next)).toContain("2024");
  expect(separatorAt(0, new Date())).toBe("");
});
