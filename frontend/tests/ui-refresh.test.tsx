import { expect, it } from "vitest";
import { threadDateGroupLabel } from "../src/components/thread-date";

it("groups Today, Yesterday, Previous 7 days and Older", () => {
  const now = new Date(2026, 11, 31, 12);
  expect(threadDateGroupLabel(undefined, now)).toBe("Today");
  expect(threadDateGroupLabel(new Date(2026, 11, 31, 9), now)).toBe("Today");
  expect(threadDateGroupLabel(new Date(2026, 11, 30, 9), now)).toBe("Yesterday");
  expect(threadDateGroupLabel(new Date(2026, 11, 24, 9), now)).toBe("Previous 7 days");
  expect(threadDateGroupLabel(new Date(2026, 11, 23, 9), now)).toBe("Older");
});
