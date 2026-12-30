import { describe, expect, it } from "vitest";
import { describeChatError } from "../src/lib/chat-error";

const rejected = (status: number, body: object) => ({
  code: "unknown",
  message: `Status ${status}: ${JSON.stringify(body)}`,
});

describe("chat error popup text", () => {
  it("uses the daily-limit error as the title with the limit and reset time", () => {
    const display = describeChatError(
      rejected(429, {
        reason: "daily_limit",
        limit: 3,
        reset_at: "2026-12-06T00:00:00Z",
        detail: "Daily reply limit reached.",
      }),
    );

    expect(display.title).toBe("Daily reply limit reached.");
    expect(display.detail).toContain("all 3 replies");
    expect(display.detail).toContain("Chat is available again");
  });

  it("uses the concurrent-limit error as the title", () => {
    const display = describeChatError(
      rejected(429, { reason: "concurrent_limit", detail: "A reply is already running." }),
    );

    expect(display.title).toBe("A reply is already running.");
  });

  it("tells the guest to retry after a missing or expired session", () => {
    const display = describeChatError(
      rejected(401, { detail: "Your guest session is missing or has expired." }),
    );

    expect(display.title).toBe("Your session needed refreshing.");
    expect(display.detail).toContain("Retry");
  });

  it("never displays untrusted errors or response details", () => {
    for (const error of ["provider secret", rejected(503, { detail: "provider secret" }), rejected(429, { reason: "daily_limit", detail: "provider secret" })]) {
      expect(JSON.stringify(describeChatError(error))).not.toContain("provider secret");
    }
  });

  it("provides actions for timeouts and invalid requests", () => {
    expect(describeChatError(rejected(504, {})).detail).toContain("shorter");
    expect(describeChatError(rejected(413, {})).detail).toContain("attachment");
    expect(describeChatError(rejected(422, {})).detail).toContain("attachments");
  });
});

it("handles null and invalid gateway responses without exposing the response body", () => {
  for (const message of ["Status 502: null", "Status 502: <html>bad gateway</html>"]) {
    expect(describeChatError(message)).toEqual({
      title: "Something went wrong",
      detail: "The response could not be completed. Please try again.",
    });
  }
});

it("keeps status-specific guidance when a proxy returns HTML or an empty body", () => {
  expect(describeChatError("Status 413: <html>proxy</html>").detail).toContain("attachment");
  expect(describeChatError("Status 504: ").detail).toContain("shorter");
  expect(describeChatError("Status 401: null").detail).toContain("Retry");
});
