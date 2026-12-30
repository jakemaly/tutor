import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { cleanup } from "@testing-library/react";
import { ImagePreview } from "../src/components/assistant-ui/elements/image-preview";
import { safeImageSource } from "../src/lib/attachments";

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

it("opens and dismisses an image with the keyboard", () => {
  HTMLDialogElement.prototype.showModal = function () { this.setAttribute("open", ""); };
  render(<ImagePreview src="/api/attachments/123" name="diagram.png" />);
  fireEvent.click(screen.getByRole("button", { name: "Enlarge diagram.png" }));
  expect(screen.getByRole("dialog", { name: "diagram.png" })).toBeTruthy();
  fireEvent.keyDown(document, { key: "Escape" });
  expect(screen.queryByRole("dialog")).toBeNull();
});

it("shows an unavailable state when loading fails", () => {
  render(<ImagePreview src="/api/attachments/123" name="diagram.png" />);
  fireEvent.error(screen.getByAltText("diagram.png"));
  expect(screen.getByText("Image unavailable: diagram.png")).toBeTruthy();
});

it("does not load remote or unsafe image URLs", () => {
  expect(safeImageSource("https://example.com/tracker.png")).toBeUndefined();
  expect(safeImageSource("//example.com/image.png")).toBeUndefined();
  expect(safeImageSource("javascript:alert(1)")).toBeUndefined();
  expect(safeImageSource("/api/attachments/abc")).toBe("/api/attachments/abc");
});
