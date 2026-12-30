import { afterEach, expect, it } from "vitest";
import { setWebSearchConsent, takeWebSearchConsent } from "../src/lib/web-search-consent";

afterEach(() => setWebSearchConsent(undefined, false));

it("only permits the selected thread's next submission", () => {
  expect(takeWebSearchConsent("first")).toBe(false);
  setWebSearchConsent("first", true);
  expect(takeWebSearchConsent("second")).toBe(false);
  expect(takeWebSearchConsent("first")).toBe(true);
  expect(takeWebSearchConsent("first")).toBe(false);
});

it("clears consent when switching threads", () => {
  setWebSearchConsent("first", true);
  setWebSearchConsent(undefined, false);
  expect(takeWebSearchConsent("first")).toBe(false);
});
