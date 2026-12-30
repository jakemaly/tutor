import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { GeneratedToolView } from "./study-element-tool";

const question = { kind: "mcq", question: "Pick one", options: [{ id: "a", label: "Alpha" }, { id: "b", label: "Beta" }], correct_option_ids: ["a"] };
const document = { url: "/api/artifacts/abc", filename: "guide.pdf", format: "pdf", title: "Guide", size: 1024, expires_at: Date.now() / 1000 + 1800, outline: [{ heading: "Basics", blocks: 1 }] };
const status = { type: "complete" };
afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

it("records deck answers with their original index and grades only after saving", async () => {
  const record = vi.fn().mockResolvedValue(undefined);
  render(<GeneratedToolView tool="present_study_elements" args={{ title: "Practice", elements: [question, question] }} result={{ presented: true }} status={status} recordInteraction={record} />);
  fireEvent.click(screen.getByRole("button", { name: "Next" }));
  fireEvent.click(screen.getByRole("radio", { name: "Alpha" }));
  fireEvent.click(screen.getByRole("button", { name: "Check answer" }));
  await screen.findByText("Correct!");
  expect(record).toHaveBeenCalledWith({ type: "action", payload: { study_element_index: 1, selected_option_ids: ["a"] } });
  fireEvent.click(screen.getByRole("button", { name: "Previous" }));
  fireEvent.click(screen.getByRole("button", { name: "Next" }));
  expect(screen.getByText("Correct!")).toBeTruthy();
});

it("does not show raw interaction errors", async () => {
  render(<GeneratedToolView tool="present_study_element" args={question} result={{ presented: true }} status={status} recordInteraction={vi.fn().mockRejectedValue(new Error("private details"))} />);
  fireEvent.click(screen.getByRole("radio", { name: "Alpha" }));
  fireEvent.click(screen.getByRole("button", { name: "Check answer" }));
  expect((await screen.findByRole("alert")).textContent).not.toContain("private details");
});

it("previews a PDF through its owner-scoped URL and releases the blob", async () => {
  const fetch = vi.fn().mockResolvedValue({ ok: true, blob: async () => new Blob(["pdf"]) });
  vi.stubGlobal("fetch", fetch);
  vi.stubGlobal("URL", { createObjectURL: vi.fn(() => "blob:preview"), revokeObjectURL: vi.fn() });
  const { unmount } = render(<GeneratedToolView tool="create_study_document" args={{ format: "pdf" }} result={document} status={status} />);
  fireEvent.click(screen.getByRole("button", { name: "Preview" }));
  await waitFor(() => expect(fetch).toHaveBeenCalledWith("/api/artifacts/abc?inline=true"));
  expect((await screen.findByTitle("Preview of Guide")).getAttribute("src")).toBe("blob:preview");
  unmount();
  expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:preview");
});

it("shows expiry after a missing file and hides document actions", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ status: 404, ok: false }));
  render(<GeneratedToolView tool="create_study_document" args={{ format: "pdf" }} result={document} status={status} />);
  fireEvent.click(screen.getByRole("button", { name: "Download" }));
  expect((await screen.findByRole("alert")).textContent).toContain("expired");
  expect(screen.queryByRole("button", { name: "Download" })).toBeNull();
});


it.each([
  [{ kind: "flashcard", question: "Front", options: [{ id: "a", label: "Back" }] }, "button", "Reveal flashcard answer"],
  [{ ...question, kind: "mcq" }, "radio", "Alpha"],
  [{ ...question, kind: "true_false", options: [{ id: "a", label: "True" }, { id: "b", label: "False" }] }, "radio", "True"],
  [{ ...question, kind: "multi_select" }, "checkbox", "Alpha"],
] as const)("renders the $kind study variant", (element, role, name) => {
  render(<GeneratedToolView tool="present_study_element" args={element} result={{ presented: true }} status={status} />);
  expect(screen.getByRole(role, { name: new RegExp(name) })).toBeTruthy();
});

it("shows a Word document download without a PDF preview", () => {
  render(<GeneratedToolView tool="create_study_document" args={{ format: "docx" }} result={{ ...document, format: "docx", filename: "guide.docx" }} status={status} />);
  expect(screen.getByRole("button", { name: "Download" })).toBeTruthy();
  expect(screen.queryByRole("button", { name: "Preview" })).toBeNull();
});

it("downloads the owner-scoped artifact with its filename", async () => {
  const fetch = vi.fn().mockResolvedValue({ ok: true, blob: async () => new Blob(["file"]) });
  vi.stubGlobal("fetch", fetch);
  vi.stubGlobal("URL", { createObjectURL: vi.fn(() => "blob:download"), revokeObjectURL: vi.fn() });
  const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) {
    expect(this.download).toBe("guide.pdf");
    expect(this.href).toBe("blob:download");
  });
  render(<GeneratedToolView tool="create_study_document" args={{ format: "pdf" }} result={document} status={status} />);
  fireEvent.click(screen.getByRole("button", { name: "Download" }));
  await waitFor(() => expect(click).toHaveBeenCalledOnce());
  expect(fetch).toHaveBeenCalledWith("/api/artifacts/abc");
});
