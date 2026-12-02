import { describe, expect, it, vi } from "vitest";
import { SavedThreadHistoryAdapter } from "../src/lib/saved-threads";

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
