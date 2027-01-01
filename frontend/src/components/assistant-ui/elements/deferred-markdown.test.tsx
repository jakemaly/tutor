import { describe, expect, it, vi } from "vitest";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { createDeferredMarkdown } from "./deferred-markdown";
import type { ComponentType } from "react";

describe("deferred Markdown", () => {
  it("keeps text visible while loading and shows formatted content when ready", async () => {
    let resolve!: (module: { default: ComponentType }) => void;
    const load = () => new Promise<{ default: ComponentType }>((done) => { resolve = done; });
    const Text = createDeferredMarkdown(load);
    render(<Text text="Plain answer" />);
    expect(screen.getByText("Plain answer")).toBeTruthy();
    resolve({ default: () => <strong>Formatted answer</strong> });
    expect(await screen.findByText("Formatted answer")).toBeTruthy();
    cleanup();
  });

  it("keeps text visible if loading fails", async () => {
    const error = vi.spyOn(console, "error").mockImplementation(() => {});
    const Text = createDeferredMarkdown(() => Promise.reject(new Error("load failed")));
    render(<Text text="Plain answer" />);
    await waitFor(() => expect(error).toHaveBeenCalled());
    expect(screen.getByText("Plain answer")).toBeTruthy();
    cleanup();
    error.mockRestore();
  });

  it("loads again for messages shown after a failed load", async () => {
    const error = vi.spyOn(console, "error").mockImplementation(() => {});
    const load = vi.fn()
      .mockRejectedValueOnce(new Error("load failed"))
      .mockResolvedValue({ default: () => <strong>Formatted answer</strong> });
    const Text = createDeferredMarkdown(load);
    render(<Text text="Plain answer" />);
    await waitFor(() => expect(error).toHaveBeenCalled());
    expect(load).toHaveBeenCalledTimes(1);
    cleanup();
    render(<Text text="Plain answer" />);
    expect(await screen.findByText("Formatted answer")).toBeTruthy();
    cleanup();
    error.mockRestore();
  });
});
