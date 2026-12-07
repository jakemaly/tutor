// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

type ChatLimits = typeof import("../src/lib/chat-limits");

const NOW = Date.parse("2026-12-05T20:00:00Z");
const RESET = "2026-12-06T00:00:00Z";

// Each test gets a fresh module so the in-memory store starts empty.
async function load(): Promise<ChatLimits> {
  vi.resetModules();
  return import("../src/lib/chat-limits");
}

function limitResponse(body: object, headers: Record<string, string> = {}) {
  return new Response(JSON.stringify(body), {
    status: 429,
    headers: { "Content-Type": "application/json", ...headers },
  });
}

beforeEach(() => {
  // Only timers and the clock: Response body reads must keep running normally.
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "Date"] });
  vi.setSystemTime(NOW);
  window.localStorage.clear();
});

afterEach(() => {
  vi.useRealTimers();
});

describe("parseLimitResponse", () => {
  it("reads the daily limit and reset time returned by the API", async () => {
    const { parseLimitResponse } = await load();

    expect(
      parseLimitResponse(429, { reason: "daily_limit", limit: 250, reset_at: RESET }, "14400"),
    ).toEqual({ reason: "daily_limit", limit: 250, resetAt: Date.parse(RESET) });
  });

  it("uses a lower configured limit exactly as the API returns it", async () => {
    const { parseLimitResponse } = await load();

    expect(parseLimitResponse(429, { reason: "daily_limit", limit: 3, reset_at: RESET }, null))
      .toMatchObject({ limit: 3 });
  });

  it("falls back to Retry-After when reset_at is unusable", async () => {
    const { parseLimitResponse } = await load();

    expect(parseLimitResponse(429, { reason: "daily_limit", limit: 2 }, "60", NOW)).toEqual({
      reason: "daily_limit",
      limit: 2,
      resetAt: NOW + 60_000,
    });
  });

  it("keeps the concurrent limit distinct and ignores other failures", async () => {
    const { parseLimitResponse } = await load();

    expect(parseLimitResponse(429, { reason: "concurrent_limit" }, null)).toEqual({
      reason: "concurrent_limit",
    });
    expect(parseLimitResponse(503, { detail: "down" }, null)).toBeNull();
    expect(parseLimitResponse(429, { reason: "something_else" }, null)).toBeNull();
    expect(parseLimitResponse(401, { detail: "session" }, null)).toBeNull();
  });
});

describe("chat limit store", () => {
  it("holds a daily limit until reset, then clears it", async () => {
    const limits = await load();
    const listener = vi.fn();
    limits.subscribeChatLimit(listener);

    await limits.recordChatResponse(
      limitResponse({ reason: "daily_limit", limit: 250, reset_at: RESET }, { "Retry-After": "14400" }),
    );

    expect(limits.getChatLimit()).toEqual({
      reason: "daily_limit",
      limit: 250,
      resetAt: Date.parse(RESET),
    });
    expect(listener).toHaveBeenCalled();

    vi.advanceTimersByTime(Date.parse(RESET) - NOW - 1);
    expect(limits.getChatLimit()?.reason).toBe("daily_limit");
    vi.advanceTimersByTime(1);
    expect(limits.getChatLimit()).toBeNull();
    expect(window.localStorage.getItem("tutor.dailyChatLimit")).toBeNull();
  });

  it("restores the daily limit after a reload in the same browser", async () => {
    const first = await load();
    await first.recordChatResponse(
      limitResponse({ reason: "daily_limit", limit: 250, reset_at: RESET }),
    );

    const reloaded = await load();

    expect(reloaded.getChatLimit()).toEqual({
      reason: "daily_limit",
      limit: 250,
      resetAt: Date.parse(RESET),
    });
  });

  it("drops a stored limit whose reset has passed", async () => {
    window.localStorage.setItem(
      "tutor.dailyChatLimit",
      JSON.stringify({ limit: 250, resetAt: NOW - 1 }),
    );

    expect((await load()).getChatLimit()).toBeNull();
  });

  it("leaves the response body readable for the runtime's error popup", async () => {
    const limits = await load();
    const response = limitResponse({ reason: "concurrent_limit", detail: "A reply is already running." });

    await limits.recordChatResponse(response);

    expect(limits.getChatLimit()).toEqual({ reason: "concurrent_limit" });
    expect(await response.text()).toContain("concurrent_limit");
  });

  it("clears a concurrent notice on a new attempt or an admitted reply, never storing it", async () => {
    const limits = await load();
    await limits.recordChatResponse(limitResponse({ reason: "concurrent_limit" }));
    expect(window.localStorage.getItem("tutor.dailyChatLimit")).toBeNull();

    limits.clearConcurrentLimit();
    expect(limits.getChatLimit()).toBeNull();

    await limits.recordChatResponse(limitResponse({ reason: "concurrent_limit" }));
    await limits.recordChatResponse(new Response("", { status: 200 }));
    expect(limits.getChatLimit()).toBeNull();
  });

  it("keeps a daily limit when an earlier admitted reply arrives late", async () => {
    const limits = await load();
    await limits.recordChatResponse(
      limitResponse({ reason: "daily_limit", limit: 3, reset_at: RESET }),
    );

    await limits.recordChatResponse(new Response("", { status: 200 }));

    expect(limits.getChatLimit()?.reason).toBe("daily_limit");
    expect(window.localStorage.getItem("tutor.dailyChatLimit")).not.toBeNull();
  });

  it("does not let a concurrent response hide an active daily limit", async () => {
    const limits = await load();
    await limits.recordChatResponse(
      limitResponse({ reason: "daily_limit", limit: 250, reset_at: RESET }),
    );

    await limits.recordChatResponse(limitResponse({ reason: "concurrent_limit" }));
    limits.clearConcurrentLimit();

    expect(limits.getChatLimit()?.reason).toBe("daily_limit");
  });

  it("picks up a daily limit from a message error but ignores stale or concurrent ones", async () => {
    const limits = await load();
    const status = (body: object) => ({ message: `Status 429: ${JSON.stringify(body)}` });

    limits.recordChatError(status({ reason: "concurrent_limit" }));
    limits.recordChatError(
      status({ reason: "daily_limit", limit: 3, reset_at: "2026-12-05T00:00:00Z" }),
    );
    expect(limits.getChatLimit()).toBeNull();

    limits.recordChatError(status({ reason: "daily_limit", limit: 3, reset_at: RESET }));
    expect(limits.getChatLimit()).toEqual({
      reason: "daily_limit",
      limit: 3,
      resetAt: Date.parse(RESET),
    });
  });
});
