import { afterEach, beforeEach, expect, it, vi } from "vitest";

let consent: typeof import("../src/lib/web-search-consent");
let setWebSearchConsent: typeof consent.setWebSearchConsent;
let takeWebSearchConsent: typeof consent.takeWebSearchConsent;

beforeEach(async () => {
  vi.resetModules();
  consent = await import("../src/lib/web-search-consent");
  ({ setWebSearchConsent, takeWebSearchConsent } = consent);
});

const first = { id: "one", parentId: null, content: [{ type: "text", text: "First" }], attachments: [] };
const next = { id: "two", parentId: "reply", content: [{ type: "text", text: "Next" }], attachments: [] };

afterEach(() => {
  setWebSearchConsent(undefined, false);
  vi.restoreAllMocks();
  sessionStorage.clear();
});

it("retains consent for retries of the exact submitted message", async () => {
  setWebSearchConsent("first", true);
  expect(await takeWebSearchConsent("first", first)).toBe(true);
  expect(await takeWebSearchConsent("first", first)).toBe(true);
  expect(await takeWebSearchConsent("first", first)).toBe(true);
  expect(await takeWebSearchConsent("first", next)).toBe(false);
  expect(await takeWebSearchConsent("first", next)).toBe(false);
  setWebSearchConsent("first", true);
  expect(await takeWebSearchConsent("first", { ...next, id: "three", parentId: "reply-two" })).toBe(true);
});

it.each([false, true])("clears pending consent on retry (reloaded %s)", async (reload) => {
  setWebSearchConsent("first", true);
  expect(await takeWebSearchConsent("first", first)).toBe(true);
  if (reload) vi.resetModules();
  const retry = await import("../src/lib/web-search-consent");
  retry.setWebSearchConsent("first", true);
  expect(await retry.takeWebSearchConsent("first", first)).toBe(true);
  expect(await retry.takeWebSearchConsent("first", next)).toBe(false);
});

it("does not apply consent to edited messages, including edits with the same id", async () => {
  setWebSearchConsent("first", true);
  expect(await takeWebSearchConsent("first", first)).toBe(true);
  expect(await takeWebSearchConsent("first", { ...first, content: [{ type: "text", text: "Edited" }] })).toBe(false);
  setWebSearchConsent(undefined, false);
  setWebSearchConsent("first", true);
  expect(await takeWebSearchConsent("first", first)).toBe(true);
  setWebSearchConsent("first", true);
  expect(await takeWebSearchConsent("first", { ...first, id: "edit", content: [{ type: "text", text: "Edited" }] })).toBe(false);
});

it("retains exact submitted consent after switching threads and reloading", async () => {
  setWebSearchConsent("local-first", true);
  expect(await takeWebSearchConsent("local-first", first, "remote-first")).toBe(true);
  setWebSearchConsent(undefined, false);
  expect(await takeWebSearchConsent("local-second", first, "remote-second")).toBe(false);
  vi.resetModules();
  const reloaded = await import("../src/lib/web-search-consent");
  expect(await reloaded.takeWebSearchConsent("new-local-first", first, "remote-first")).toBe(true);
  expect(await reloaded.takeWebSearchConsent("new-local-first", { ...first, id: "other" }, "remote-first")).toBe(false);
  expect(await reloaded.takeWebSearchConsent("new-local-first", { ...first, content: [{ type: "text", text: "Edited" }] }, "remote-first")).toBe(false);
  reloaded.setWebSearchConsent(undefined, false);
});

it("fails closed without a thread or user message", async () => {
  setWebSearchConsent("first", true);
  expect(await takeWebSearchConsent(undefined, first)).toBe(false);
  expect(await takeWebSearchConsent("first", undefined)).toBe(false);
});

it("continues safely when storage is blocked", async () => {
  vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => { throw new Error("blocked"); });
  vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => { throw new Error("blocked"); });
  setWebSearchConsent("first", true);
  expect(await takeWebSearchConsent("first", first, "remote-first")).toBe(true);
  setWebSearchConsent(undefined, false);
  expect(await takeWebSearchConsent("first", first, "remote-first")).toBe(true);
  expect(await takeWebSearchConsent("second", first, "remote-second")).toBe(false);
});
