import type { ComponentProps } from "react";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";

const frame = vi.hoisted(() => ({ renderHtml: vi.fn(), dispose: vi.fn(), loaded: vi.fn() }));
vi.mock("safe-content-frame", () => ({ SafeContentFrame: class { renderHtml = frame.renderHtml; } }));
import { backendToolToolkit } from "./backend-tool-toolkit";

const HtmlPreview = backendToolToolkit.present_html_preview.render;
afterEach(() => { cleanup(); vi.clearAllMocks(); });

it("renders HTML in the isolated preview and disposes it on removal", async () => {
  const iframe = document.createElement("iframe");
  frame.loaded.mockResolvedValue(undefined);
  frame.renderHtml.mockResolvedValue({ iframe, dispose: frame.dispose, fullyLoadedPromiseWithTimeout: frame.loaded });
  const { unmount } = render(<HtmlPreview {...({ args: { title: "Diagram", html: "<p>Example</p>" }, status: { type: "complete" } } as unknown as ComponentProps<typeof HtmlPreview>)} />);
  const container = screen.getByLabelText("Diagram isolated HTML preview");
  await waitFor(() => expect(frame.renderHtml).toHaveBeenCalledWith("<p>Example</p>", container, expect.objectContaining({ signal: expect.any(AbortSignal) })));
  await waitFor(() => expect(iframe.title).toBe("Diagram"));
  unmount();
  expect(frame.dispose).toHaveBeenCalledOnce();
});

it("loads the preview again when a student presses Retry", async () => {
  frame.renderHtml.mockRejectedValueOnce(new Error("blocked"));
  frame.renderHtml.mockResolvedValue({ iframe: document.createElement("iframe"), dispose: frame.dispose, fullyLoadedPromiseWithTimeout: frame.loaded });
  render(<HtmlPreview {...({ args: { title: "Diagram", html: "<p>Example</p>" }, status: { type: "complete" } } as unknown as ComponentProps<typeof HtmlPreview>)} />);
  fireEvent.click(await screen.findByRole("button", { name: "Retry" }));
  await waitFor(() => expect(screen.queryByRole("alert")).toBeNull());
  expect(frame.renderHtml).toHaveBeenCalledTimes(2);
});
