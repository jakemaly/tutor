import { afterEach, expect, it } from "vitest";
import { setWebSearchConsent, takeWebSearchConsent } from "../src/lib/web-search-consent";

const first = { id: "one", parentId: null, content: [{ type: "text", text: "First" }], attachments: [] };
const next = { id: "two", parentId: "reply", content: [{ type: "text", text: "Next" }], attachments: [] };

afterEach(() => setWebSearchConsent(undefined, false));

it("retains consent for retries of the exact submitted message", () => {
  setWebSearchConsent("first", true);
  expect(takeWebSearchConsent("first", first)).toBe(true);
  expect(takeWebSearchConsent("first", first)).toBe(true);
  expect(takeWebSearchConsent("first", first)).toBe(true);
  expect(takeWebSearchConsent("first", next)).toBe(false);
  expect(takeWebSearchConsent("first", next)).toBe(false);
  setWebSearchConsent("first", true);
  expect(takeWebSearchConsent("first", { ...next, id: "three", parentId: "reply-two" })).toBe(true);
});

it("does not apply consent to edited messages, including edits with the same id", () => {
  setWebSearchConsent("first", true);
  expect(takeWebSearchConsent("first", first)).toBe(true);
  expect(takeWebSearchConsent("first", { ...first, content: [{ type: "text", text: "Edited" }] })).toBe(false);
  setWebSearchConsent(undefined, false);
  setWebSearchConsent("first", true);
  expect(takeWebSearchConsent("first", first)).toBe(true);
  setWebSearchConsent("first", true);
  expect(takeWebSearchConsent("first", { ...first, id: "edit", content: [{ type: "text", text: "Edited" }] })).toBe(false);
});

it("clears consent when switching threads, including when returning", () => {
  setWebSearchConsent("first", true);
  expect(takeWebSearchConsent("first", first)).toBe(true);
  setWebSearchConsent(undefined, false);
  expect(takeWebSearchConsent("second", first)).toBe(false);
  setWebSearchConsent(undefined, false);
  expect(takeWebSearchConsent("first", first)).toBe(false);
});

it("fails closed without a thread or user message", () => {
  setWebSearchConsent("first", true);
  expect(takeWebSearchConsent(undefined, first)).toBe(false);
  expect(takeWebSearchConsent("first", undefined)).toBe(false);
});
