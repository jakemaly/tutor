import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { backendToolToolkit } from "./backend-tool-toolkit";

const question = { kind: "mcq", question: "Pick one", options: [{ id: "a", label: "Alpha" }, { id: "b", label: "Beta" }], correct_option_ids: ["a"] };
const document = { url: "/api/artifacts/abc", filename: "guide.pdf", format: "pdf", title: "Guide", size: 1024, expires_at: Date.now() / 1000 + 1800, outline: [{ heading: "Basics", blocks: 1 }] };
const show = (tool: keyof typeof backendToolToolkit, args: unknown, result?: unknown, record?: unknown, status: unknown = { type: "complete" }) => {
  const View = backendToolToolkit[tool].render as React.FC<Record<string, unknown>>;
  return render(<View args={args} result={result} status={status} unstable_recordInteraction={record} />);
};
afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

it("records deck answers with their original index and grades only after saving", async () => {
  const record = vi.fn().mockResolvedValue(undefined);
  show("present_study_elements", { title: "Practice", elements: [question, question] }, { presented: true }, record);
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
  show("present_study_element", question, { presented: true }, vi.fn().mockRejectedValue(new Error("private details")));
  fireEvent.click(screen.getByRole("radio", { name: "Alpha" }));
  fireEvent.click(screen.getByRole("button", { name: "Check answer" }));
  expect((await screen.findByRole("alert")).textContent).not.toContain("private details");
});

it("previews a PDF through its owner-scoped URL and releases the blob", async () => {
  const fetch = vi.fn().mockResolvedValue({ ok: true, blob: async () => new Blob(["pdf"]) });
  vi.stubGlobal("fetch", fetch);
  vi.stubGlobal("URL", { createObjectURL: vi.fn(() => "blob:preview"), revokeObjectURL: vi.fn() });
  const { unmount } = show("create_study_document", { format: "pdf" }, document);
  fireEvent.click(screen.getByRole("button", { name: "Preview" }));
  await waitFor(() => expect(fetch).toHaveBeenCalledWith("/api/artifacts/abc?inline=true"));
  expect((await screen.findByTitle("Preview of Guide")).getAttribute("src")).toBe("blob:preview");
  unmount();
  expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:preview");
});

it("does not create a preview for a file that arrives after the card is gone", async () => {
  let arrive!: (value: unknown) => void;
  vi.stubGlobal("fetch", vi.fn(() => new Promise((resolve) => { arrive = resolve; })));
  vi.stubGlobal("URL", { createObjectURL: vi.fn(), revokeObjectURL: vi.fn() });
  const { unmount } = show("create_study_document", { format: "pdf" }, document);
  fireEvent.click(screen.getByRole("button", { name: "Preview" }));
  unmount();
  arrive({ ok: true, blob: async () => new Blob(["pdf"]) });
  await new Promise((resolve) => setTimeout(resolve));
  expect(URL.createObjectURL).not.toHaveBeenCalled();
});

it("shows expiry after a missing file and hides document actions", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ status: 404, ok: false }));
  show("create_study_document", { format: "pdf" }, document);
  fireEvent.click(screen.getByRole("button", { name: "Download" }));
  expect((await screen.findByRole("alert")).textContent).toContain("expired");
  expect(screen.queryByRole("button", { name: "Download" })).toBeNull();
});


it.each([
  [{ ...question, kind: "mcq" }, "radio", "Alpha"],
  [{ ...question, kind: "true_false", options: [{ id: "a", label: "True" }, { id: "b", label: "False" }] }, "radio", "True"],
  [{ ...question, kind: "multi_select" }, "checkbox", "Alpha"],
] as const)("renders the $kind study variant", (element, role, name) => {
  show("present_study_element", element, { presented: true });
  expect(screen.getByRole(role, { name: new RegExp(name) })).toBeTruthy();
});

it("shows a Word document download without a PDF preview", () => {
  show("create_study_document", { format: "docx" }, { ...document, format: "docx", filename: "guide.docx" });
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
  show("create_study_document", { format: "pdf" }, document);
  fireEvent.click(screen.getByRole("button", { name: "Download" }));
  await waitFor(() => expect(click).toHaveBeenCalledOnce());
  expect(fetch).toHaveBeenCalledWith("/api/artifacts/abc");
});

it("shows loading while streaming and hides failed output", () => {
  show("present_study_element", {}, undefined, undefined, { type: "running" });
  expect(screen.getByText("Preparing…")).toBeTruthy();
  cleanup();
  for (const [result, type] of [[{ error: "secret" }, "complete"], [{ presented: false }, "complete"], [undefined, "incomplete"]] as const) {
    show("present_study_element", question, result, undefined, { type });
    expect(screen.getByRole("alert").textContent).not.toContain("secret");
    cleanup();
  }
});

it("names a flashcard by its visible face", () => {
  show("present_study_element", { kind: "flashcard", question: "Front", options: [{ id: "a", label: "Back" }] });
  fireEvent.click(screen.getByRole("button", { name: "Question: Front. Reveal flashcard answer" }));
  expect(screen.getByRole("button", { name: "Answer: Back. Show flashcard question" })).toBeTruthy();
});

it("shows the correct answer after a wrong choice", async () => {
  show("present_study_element", question, undefined, vi.fn().mockResolvedValue(undefined));
  fireEvent.click(screen.getByRole("radio", { name: "Beta" }));
  fireEvent.click(screen.getByRole("button", { name: "Check answer" }));
  expect(await screen.findByText("Not quite.")).toBeTruthy();
  expect(screen.getByText(/Correct answer: Alpha/)).toBeTruthy();
});
