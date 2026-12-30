import type { ComponentProps } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";

const state = vi.hoisted(() => ({ message: { parts: [] as unknown[] } }));
vi.mock("@assistant-ui/react", () => ({ useAuiState: (selector: (state: unknown) => unknown) => selector(state) }));

import { ActivityGroup, WebSearchToolStatus } from "./activity";

afterEach(cleanup);

describe("activity components", () => {
  it("opens a timeline with its tool content", () => {
    state.message.parts = [{ type: "tool-call", toolName: "web_search", result: {} }];
    render(<ActivityGroup groupKey="tools" indices={[0]}><span>Tool content</span></ActivityGroup>);
    fireEvent.click(screen.getByRole("button", { name: /1 step/ }));
    expect(screen.getByText("Tool content")).toBeTruthy();
  });

  it("renders safe search results and distinguishes cancellation and failure", () => {
    const { rerender } = render(<WebSearchToolStatus {...({ args: { query: "algebra" }, status: { type: "complete" }, result: { results: [{ title: "Example", url: "https://example.com/path" }, { title: "Unsafe", url: "javascript:alert(1)" }] } } as unknown as ComponentProps<typeof WebSearchToolStatus>)} />);
    expect(screen.getByRole("link", { name: /Example/ }).getAttribute("href")).toBe("https://example.com/path");
    expect(screen.queryByText("Unsafe")).toBeNull();
    expect(screen.getByText("Found 1 source")).toBeTruthy();
    rerender(<WebSearchToolStatus {...({ args: {}, status: { type: "incomplete", reason: "cancelled" } } as unknown as ComponentProps<typeof WebSearchToolStatus>)} />);
    expect(screen.getByText("Search cancelled")).toBeTruthy();
    rerender(<WebSearchToolStatus {...({ args: {}, status: { type: "incomplete", reason: "error" } } as unknown as ComponentProps<typeof WebSearchToolStatus>)} />);
    expect(screen.getByText("Search failed")).toBeTruthy();
  });
});
