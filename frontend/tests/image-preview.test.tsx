import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { cleanup } from "@testing-library/react";
import { ImagePreview } from "../src/components/assistant-ui/elements/image-preview";
import { safeImageSource } from "../src/lib/attachments";

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

it("opens an image and clears it when the dialog closes", () => {
  HTMLDialogElement.prototype.showModal = function () { this.setAttribute("open", ""); };
  render(<ImagePreview src="/api/attachments/123" name="diagram.png" />);
  fireEvent.click(screen.getByRole("button", { name: "Enlarge diagram.png" }));
  fireEvent(screen.getByRole("dialog", { name: "diagram.png" }), new Event("close"));
  expect(screen.queryByRole("dialog")).toBeNull();
});

it("shows an unavailable state when loading fails", () => {
  render(<ImagePreview src="/api/attachments/123" name="diagram.png" />);
  fireEvent.error(screen.getByAltText("diagram.png"));
  expect(screen.getByText("Image unavailable: diagram.png")).toBeTruthy();
});

it("supports web images without credentials and rejects unsafe URLs", () => {
  expect(safeImageSource("https://example.com/diagram.png")).toBe("https://example.com/diagram.png");
  expect(safeImageSource("http://example.com/diagram.png")).toBe("http://example.com/diagram.png");
  expect(safeImageSource("https://user:pass@example.com/diagram.png")).toBeUndefined();
  expect(safeImageSource("https://")).toBeUndefined();
  expect(safeImageSource("//example.com/image.png")).toBeUndefined();
  expect(safeImageSource("javascript:alert(1)")).toBeUndefined();
  expect(safeImageSource("/api/attachments/abc")).toBe("/api/attachments/abc");
});

it("opens a linked image in the dialog instead of following the link", () => {
  HTMLDialogElement.prototype.showModal = function () { this.setAttribute("open", ""); };
  HTMLDialogElement.prototype.close = function () { this.removeAttribute("open"); };
  render(<a href="https://example.com/"><ImagePreview src="/api/attachments/123" name="diagram.png" /></a>);
  expect(fireEvent.click(screen.getByRole("button", { name: "Enlarge diagram.png" }))).toBe(false);
  expect(fireEvent.click(screen.getByRole("button", { name: "Close image" }))).toBe(false);
});
