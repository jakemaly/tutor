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

  it("shows a truthful waiting status without polling or operator details", async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    const { rerender } = render(<AssistantWaiting />);
    expect(screen.getByText("Typing")).toBeTruthy();
    await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
    expect(screen.getByText("Waiting for response")).toBeTruthy();
    expect(fetchMock).not.toHaveBeenCalled();
    state.message.parts = [{ type: "reasoning", text: "Working" }];
    rerender(<AssistantWaiting />);
    expect(screen.getByText("Thinking")).toBeTruthy();
    expect(screen.queryByAltText("Modal")).toBeNull();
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
