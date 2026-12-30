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

  it("keeps the generic title for stream errors and unknown failures", () => {
    expect(describeChatError("The reply took too long and was stopped.")).toEqual({
      title: "Something went wrong",
      detail: "The reply took too long and was stopped.",
    });
    expect(describeChatError(undefined).title).toBe("Something went wrong");
    expect(describeChatError(rejected(503, { detail: "Chat is unavailable." }))).toEqual({
      title: "Something went wrong",
      detail: "Chat is unavailable.",
    });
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
