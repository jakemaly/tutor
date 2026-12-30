// @vitest-environment jsdom
import React from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen, act } from "@testing-library/react";
import { groupAdjacentTools } from "../src/components/assistant-ui/elements/group-activity";

const state = vi.hoisted(() => ({ message: { id: "message-1", status: { type: "running" }, parts: [] as unknown[] } }));
vi.mock("@assistant-ui/react", () => ({ useAuiState: (selector: (s: unknown) => unknown) => selector(state) }));
vi.mock("../src/components/assistant-ui/elements/tool-call", () => ({ ToolCall: ({ label }: { label: string }) => <div>{label}</div> }));
vi.mock("../src/components/assistant-ui/elements/thinking-indicator", () => ({ ThinkingIndicator: ({ label, icon }: { label: string; icon?: string }) => <div>{icon === "modal" && <img alt="Modal" />}{label}</div> }));
vi.mock("../src/components/assistant-ui/elements/typing-indicator", () => ({ TypingIndicator: () => <div>Typing</div> }));
vi.mock("../src/components/assistant-ui/elements/tool-timeline", () => ({ ToolTimeline: ({ children, streaming, activeLabel }: { children: React.ReactNode; streaming: boolean; activeLabel: string }) => <div>{streaming && activeLabel}{children}</div> }));
vi.mock("../src/components/assistant-ui/elements/web-search", () => ({ WebSearch: () => <div>Search results</div> }));

import { ActivityGroup, AssistantWaiting, SkillToolStatus, WebSearchToolStatus } from "../src/components/assistant-ui/elements/activity";
import { RotatingModalIndicator, THINKING_PHRASES } from "../src/components/assistant-ui/elements/thinking-phrases";

afterEach(() => { cleanup(); vi.useRealTimers(); vi.unstubAllGlobals(); vi.restoreAllMocks(); state.message.parts = []; state.message.id = "message-1"; });

describe("assistant activity", () => {
  it("groups adjacent tools without moving text or merging separate groups", () => {
    expect(groupAdjacentTools([{ type: "text" }, { type: "tool-call" }, { type: "tool-call" }, { type: "text" }, { type: "tool-call" }])).toEqual([
      { groupKey: undefined, indices: [0] }, { groupKey: "tools", indices: [1, 2] },
      { groupKey: undefined, indices: [3] }, { groupKey: "tools", indices: [4] },
    ]);
  });

  it("keeps learner-facing study and document tools outside collapsed activity groups", () => {
    expect(groupAdjacentTools([
      { type: "tool-call", toolName: "present_study_element" },
      { type: "tool-call", toolName: "present_html_preview" },
      { type: "tool-call", toolName: "create_study_document" },
      { type: "tool-call", toolName: "load_skill" },
      { type: "tool-call", toolName: "suggest_next_prompts" },
    ])).toEqual([
      { groupKey: undefined, indices: [0] },
      { groupKey: undefined, indices: [1] },
      { groupKey: undefined, indices: [2] },
      { groupKey: "tools", indices: [3] },
      { groupKey: undefined, indices: [4] },
    ]);
  });

  it("labels cancelled tools as cancelled, not failed", () => {
    const cancelled = { type: "incomplete", reason: "cancelled" };
    render(<><SkillToolStatus {...({ args: { name: "example" }, status: cancelled } as never)} /><WebSearchToolStatus {...({ args: { query: "test" }, status: cancelled } as never)} /></>);
    expect(screen.getByText("Guidance cancelled")).toBeTruthy();
    expect(screen.getByText("Search cancelled")).toBeTruthy();
    expect(screen.queryByText("Search failed")).toBeNull();
  });

  it("shows one tool activity indicator while a search is running", () => {
    state.message.parts = [{ type: "tool-call", toolName: "web_search", status: { type: "running" } }];
    render(<><ActivityGroup groupKey="tools" indices={[0]} /><AssistantWaiting /></>);
    expect(screen.getAllByText("Searching the web")).toHaveLength(1);
    expect(screen.queryByText("Typing")).toBeNull();
  });

  it("shows observed Modal details and service counts while waiting", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        stage: "loading", request_startup: true, detail: "Loading model weights: 2 of 4 shards",
        gpu: "NVIDIA L40S", gpu_memory_mib: 46068, provider: "AWS", region: "us-east",
        weights_source: "Cached on Modal Volume",
        service: { queued: 1, running: 0, containers: 1 },
        events: [{ label: "Starting the vLLM server", at: null }],
      }),
    }));
    render(<AssistantWaiting />);
    expect(await screen.findByText("Loading model weights: 2 of 4 shards")).toBeTruthy();
    expect(screen.getByText("Loading model")).toBeTruthy();
    expect(screen.queryByText("Thinking")).toBeNull();
    expect(screen.getByAltText("Modal")).toBeTruthy();
    const details = screen.getByText("Startup details").closest("details");
    expect(details?.hasAttribute("open")).toBe(false);
    expect(screen.getByText("GPU: NVIDIA L40S (45.0 GiB) · AWS · us-east")).toBeTruthy();
    expect(screen.getByText("Modal service: 1 queued · 0 running · 1 container")).toBeTruthy();
    expect(screen.getByText("Starting the vLLM server")).toBeTruthy();
  });

  it("shows the Modal indicator while the service is waiting for a GPU", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: true, json: async () => ({
      stage: "waiting", service: { queued: 1, running: 0, containers: 0 },
    }) }));
    render(<AssistantWaiting />);
    await act(async () => {});
    expect(screen.getByText("Waiting for a GPU")).toBeTruthy();
    expect(screen.getByText("Modal has not started a GPU container yet.")).toBeTruthy();
    expect(screen.getByAltText("Modal")).toBeTruthy();
    expect(screen.queryByText("Thinking")).toBeNull();
  });

  it("transitions from allocation to restore to model thinking", async () => {
    vi.useFakeTimers();
    const response = (value: unknown) => ({ ok: true, json: async () => value });
    vi.stubGlobal("fetch", vi.fn()
      .mockResolvedValueOnce(response({ stage: "waiting", service: { queued: 1, running: 0, containers: 0 } }))
      .mockResolvedValueOnce(response({ stage: "restoring", request_startup: true, service: { queued: 1, running: 0, containers: 1 } }))
      .mockResolvedValueOnce(response({ stage: "ready" })));
    render(<AssistantWaiting />);
    await act(async () => {});
    expect(screen.getByText("Waiting for a GPU")).toBeTruthy();
    expect(screen.getByAltText("Modal")).toBeTruthy();
    await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
    expect(screen.getByText("Restoring snapshot")).toBeTruthy();
    expect(screen.getByAltText("Modal")).toBeTruthy();
    await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
    expect(screen.getByText("Thinking")).toBeTruthy();
    expect(screen.queryByAltText("Modal")).toBeNull();
  });

  it("rotates stage-specific Modal phrases and restarts with the actual new stage", async () => {
    vi.useFakeTimers();
    vi.spyOn(Math, "random").mockReturnValue(0);
    const { rerender, unmount } = render(<RotatingModalIndicator key="queue" label="Waiting for a GPU" />);
    expect(screen.getByText("Waiting for a GPU")).toBeTruthy();
    for (const expected of ["Looking for available compute", "Waiting for a little computing power", "Saving a place in the GPU queue", "Waiting for a GPU"]) {
      await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
      expect(screen.getByText(expected)).toBeTruthy();
    }
    rerender(<RotatingModalIndicator key="restore" label="Restoring snapshot" />);
    expect(screen.getByText("Restoring snapshot")).toBeTruthy();
    await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
    expect(screen.getByText("Picking up where we left off")).toBeTruthy();
    rerender(<RotatingModalIndicator key="failed" label="Model startup failed" />);
    await act(async () => { await vi.advanceTimersByTimeAsync(8000); });
    expect(screen.getByText("Model startup failed")).toBeTruthy();
    unmount();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("shows thinking when the model is ready and hides the startup indicator", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: true, json: async () => ({ stage: "ready" }) }));
    render(<AssistantWaiting />);
    expect(await screen.findByText("Thinking")).toBeTruthy();
    expect(screen.queryByAltText("Modal")).toBeNull();
    expect(screen.queryByText("Waiting for startup telemetry.")).toBeNull();
  });

  it("shows thinking for a streamed reasoning part", () => {
    state.message.parts = [{ type: "reasoning", text: "Working through this" }];
    render(<AssistantWaiting />);
    expect(screen.getByText("Thinking")).toBeTruthy();
    expect(screen.queryByAltText("Modal")).toBeNull();
  });

  it("excludes the last three thinking phrases and resets for a new message", async () => {
    vi.useFakeTimers();
    vi.spyOn(Math, "random").mockReturnValue(0);
    state.message.parts = [{ type: "reasoning", text: "Working through this" }];
    const { rerender, unmount } = render(<AssistantWaiting />);
    expect(screen.getByText(THINKING_PHRASES[0])).toBeTruthy();
    await act(async () => { await vi.advanceTimersByTimeAsync(2999); });
    expect(screen.getByText(THINKING_PHRASES[0])).toBeTruthy();
    await act(async () => { await vi.advanceTimersByTimeAsync(1); });
    expect(screen.getByText(THINKING_PHRASES[1])).toBeTruthy();
    await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
    expect(screen.getByText(THINKING_PHRASES[2])).toBeTruthy();
    await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
    expect(screen.getByText(THINKING_PHRASES[3])).toBeTruthy();
    await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
    expect(screen.getByText(THINKING_PHRASES[0])).toBeTruthy();
    state.message.id = "message-2";
    rerender(<AssistantWaiting />);
    expect(screen.getByText(THINKING_PHRASES[0])).toBeTruthy();
    state.message.parts = [{ type: "text", text: "Done" }];
    rerender(<AssistantWaiting />);
    expect(screen.queryByText(THINKING_PHRASES[0])).toBeNull();
    unmount();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("uses normal typing dots when telemetry is unavailable", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: true, json: async () => ({ stage: "unavailable" }) }));
    render(<AssistantWaiting />);
    await act(async () => {});
    expect(screen.getByText("Typing")).toBeTruthy();
    expect(screen.queryByAltText("Modal")).toBeNull();
    expect(screen.queryByText("Modal telemetry is unavailable.")).toBeNull();
  });

  it("does not show GPU startup when the service is already processing", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: true, json: async () => ({
      stage: "waiting", service: { queued: 0, running: 1, containers: 1 },
    }) }));
    render(<AssistantWaiting />);
    await act(async () => {});
    expect(screen.getByText("Typing")).toBeTruthy();
    expect(screen.queryByAltText("Modal")).toBeNull();
  });

  it("hides stale startup events once the service is processing", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: true, json: async () => ({
      stage: "loading", request_startup: false, detail: "Loading model weights", service: { queued: 0, running: 1, containers: 1 },
    }) }));
    render(<AssistantWaiting />);
    await act(async () => {});
    expect(screen.getByText("Typing")).toBeTruthy();
    expect(screen.queryByAltText("Modal")).toBeNull();
    expect(screen.queryByText("Loading model weights")).toBeNull();
  });

  it("does not attribute another container's startup to this request", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: true, json: async () => ({
      stage: "restoring", detail: "Restoring snapshot", service: { queued: 1, running: 0, containers: 1 },
    }) }));
    render(<AssistantWaiting />);
    await act(async () => {});
    expect(screen.getByText("Typing")).toBeTruthy();
    expect(screen.queryByAltText("Modal")).toBeNull();
    expect(screen.queryByText("Restoring snapshot")).toBeNull();
  });

  it("does not overlap status requests and aborts polling when text starts", async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn(() => new Promise<Response>(() => {}));
    vi.stubGlobal("fetch", fetchMock);
    const { rerender } = render(<AssistantWaiting />);
    expect(screen.getByText("Typing")).toBeTruthy();
    expect(screen.queryByAltText("Modal")).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    await act(async () => { vi.advanceTimersByTime(12000); });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(screen.getByText("Waiting for response")).toBeTruthy();
    expect(screen.queryByText("Typing")).toBeNull();
    const signal = fetchMock.mock.calls[0][1]?.signal as AbortSignal;
    state.message.parts = [{ type: "text", text: "Hello" }];
    rerender(<AssistantWaiting />);
    expect(signal.aborted).toBe(true);
  });

  it("limits typing dots after a tool completes", async () => {
    vi.useFakeTimers();
    state.message.parts = [{ type: "tool-call", toolName: "web_search", result: {} }];
    render(<AssistantWaiting />);
    expect(screen.getByText("Typing")).toBeTruthy();
    await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
    expect(screen.getByText("Waiting for response")).toBeTruthy();
    expect(screen.queryByText("Typing")).toBeNull();
  });
});
