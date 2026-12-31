import { describe, expect, it } from "vitest";
import { getWhiteboardOpen, isIncognitoId, markIncognito, setWhiteboardOpen } from "../src/lib/ui-state";

describe("ui-state", () => {
  it("toggles whiteboard flag", () => {
    setWhiteboardOpen(true);
    expect(getWhiteboardOpen()).toBe(true);
    setWhiteboardOpen(false);
    expect(getWhiteboardOpen()).toBe(false);
  });

  it("marks incognito ids individually", () => {
    markIncognito("thread-incognito");
    expect(isIncognitoId("thread-incognito")).toBe(true);
    expect(isIncognitoId("thread-regular")).toBe(false);
    expect(isIncognitoId(undefined)).toBe(false);
  });
});
