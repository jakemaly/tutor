import { describe, expect, it, vi } from "vitest";
import { SavedThreadHistoryAdapter, SavedThreadListAdapter, resetGuest } from "../src/lib/saved-threads";
import { markIncognito } from "../src/lib/ui-state";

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

it("adapter operations for incognito ids make no thread requests", async () => {
  resetGuest();
  markIncognito("incognito-adapter-id");
  const fetchMock = vi.fn(async () => new Response(null, { status: 204 }));
  vi.stubGlobal("fetch", fetchMock);
  try {
    const adapter = new SavedThreadListAdapter();
    await adapter.fetch("incognito-adapter-id");
    await adapter.rename("incognito-adapter-id", "Title");
    await adapter.archive("incognito-adapter-id");
    await adapter.unarchive("incognito-adapter-id");
    await adapter.delete("incognito-adapter-id");
    expect(fetchMock.mock.calls).toEqual([]);
  } finally {
    vi.unstubAllGlobals();
    resetGuest();
  }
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
