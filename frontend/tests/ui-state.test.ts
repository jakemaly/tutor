import { describe, expect, it } from "vitest";
import { getIncognito, getWhiteboardOpen, setIncognito, setWhiteboardOpen } from "../src/lib/ui-state";

describe("ui-state", () => {
  it("toggles whiteboard and incognito flags", () => {
    setWhiteboardOpen(true);
    setIncognito(true);
    expect(getWhiteboardOpen()).toBe(true);
    expect(getIncognito()).toBe(true);
    setWhiteboardOpen(false);
    setIncognito(false);
    expect(getWhiteboardOpen()).toBe(false);
    expect(getIncognito()).toBe(false);
  });
});
