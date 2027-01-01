import { describe, expect, it, vi } from "vitest";
import { SavedThreadHistoryAdapter, SavedThreadListAdapter } from "../src/lib/saved-threads";

it("never saves half an emoji when a title is shortened", async () => {
  const fetch = vi.fn<typeof globalThis.fetch>(async () => new Response("{}"));
  vi.stubGlobal("fetch", fetch);
  const text = `${"a".repeat(46)}😀 and more words`;
  await new SavedThreadListAdapter().generateTitle("id", [{ role: "user", content: [{ type: "text", text }] }] as unknown as Parameters<SavedThreadListAdapter["generateTitle"]>[1]);
  vi.unstubAllGlobals();
  expect(JSON.parse(String(fetch.mock.lastCall?.[1]?.body)).title).toBe(`${"a".repeat(46)}...`);
});

describe("saved thread history", () => {
  it("persists recorded tool interactions as message updates", async () => {
    const adapter = new SavedThreadHistoryAdapter(
      () => "thread-1",
      async () => "thread-1",
    );
    const update = vi.spyOn(adapter, "update").mockResolvedValue();
    const message = {
      id: "assistant-1",
      role: "assistant",
      content: [
        {
          type: "tool-call",
          toolCallId: "study-1",
          toolName: "present_study_element",
          args: {},
          unstable_interactions: {
            entries: [
              {
                type: "action",
                occurredAt: 1,
                payload: {
                  study_element_index: 0,
                  selected_option_ids: ["b"],
                },
              },
            ],
          },
        },
      ],
    };

    await adapter.unstable_copy([message as never], ["assistant-1"]);

    expect(update).toHaveBeenCalledExactlyOnceWith({
      message,
      parentId: null,
    });
  });
});

it("reports malformed saved thread data without exposing its contents", async () => {
  const { getAppError, reportAppError } = await import("../src/lib/app-error");
  const { resetGuest, SavedThreadListAdapter } = await import("../src/lib/saved-threads");
  resetGuest();
  reportAppError(null);
  vi.stubGlobal("fetch", vi.fn()
    .mockResolvedValueOnce(new Response("{}", { status: 200 }))
    .mockResolvedValueOnce(new Response("provider secret", { status: 200 })));
  try {
    await expect(new SavedThreadListAdapter().list()).rejects.toThrow("Could not access your saved conversation");
    expect(getAppError()).toBe("list");
  } finally {
    vi.unstubAllGlobals();
    resetGuest();
    reportAppError(null);
  }
});
