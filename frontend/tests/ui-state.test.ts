import { describe, expect, it } from "vitest";
import { getWhiteboardOpen, setWhiteboardOpen, getIncognito, setIncognito } from "../src/lib/ui-state";

describe("ui-state", () => {
  it("toggles whiteboard flag", () => {
    setWhiteboardOpen(true);
    expect(getWhiteboardOpen()).toBe(true);
    setWhiteboardOpen(false);
    expect(getWhiteboardOpen()).toBe(false);
  });

  it("toggles incognito flag", () => {
    setIncognito(false);
    expect(getIncognito()).toBe(false);
    setIncognito(true);
    expect(getIncognito()).toBe(true);
    setIncognito(false);
    expect(getIncognito()).toBe(false);
  });
});
