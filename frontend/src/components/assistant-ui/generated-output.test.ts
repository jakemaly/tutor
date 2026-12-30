import { describe, expect, it } from "vitest";
import { normalizeGeneratedOutput } from "./generated-output";

const options = [{ id: "a", label: "True" }, { id: "b", label: "False" }];
const question = { kind: "mcq", question: "Question?", options, correct_option_ids: ["a"] };
const artifact = { url: "/api/artifacts/abc_123", filename: "guide.pdf", format: "pdf", title: "Guide", size: 100, expires_at: 2000000000, outline: [{ heading: "One", blocks: 1 }] };
const complete = { type: "complete" } as const;

describe("generated output normalization", () => {
  it.each([
    ["present_study_element", { ...question, kind: "flashcard", options: [options[0]], correct_option_ids: [] }, undefined, "question"],
    ["present_study_element", question, { presented: true }, "question"],
    ["present_study_element", { ...question, question: "𝑥".repeat(2000) }, undefined, "question"],
    ["present_study_element", { ...question, kind: "true_false" }, undefined, "question"],
    ["present_study_element", { ...question, kind: "multi_select", correct_option_ids: ["a", "b"] }, undefined, "question"],
    ["present_study_elements", { title: "Deck", elements: [question, question] }, { presented: true }, "deck"],
    ["present_html_preview", { title: "Diagram", html: "<p>Hi</p>" }, { presented: true }, "html"],
    ["create_study_document", { format: "pdf" }, artifact, "document"],
    ["create_study_document", { format: "docx" }, { ...artifact, format: "docx" }, "document"],
  ] as const)("accepts %s as %s", (tool, args, result, kind) => {
    expect(normalizeGeneratedOutput(tool, args, result, complete)).toMatchObject({ state: "ready", output: { kind } });
  });

  it.each([
    ["present_study_element", { ...question, options: [options[0], options[0]] }, undefined],
    ["present_study_element", { ...question, explanation: {} }, undefined],
    ["present_study_element", { ...question, kind: ["mcq"] }, undefined],
    ["present_study_element", question, { presented: false }],
    ["present_html_preview", { title: "Diagram", html: "<p>Example</p>" }, { presented: false }],
    ["present_study_element", { ...question, correct_option_ids: ["a", "a"] }, undefined],
    ["present_study_elements", { title: "Deck", elements: [question, null] }, undefined],
    ["present_html_preview", { title: "Diagram", html: " ".repeat(3) }, undefined],
    ["create_study_document", {}, { ...artifact, url: "https://evil.example/file" }],
    ["create_study_document", {}, { ...artifact, outline: null }],
    ["create_study_document", {}, { ...artifact, expires_at: "tomorrow" }],
  ] as const)("rejects malformed saved %s", (tool, args, result) => {
    expect(normalizeGeneratedOutput(tool, args, result, complete)).toMatchObject({ state: "error" });
  });

  it("shows loading for streaming args and a safe error for failed tools", () => {
    expect(normalizeGeneratedOutput("present_study_element", {}, undefined, { type: "running" })).toMatchObject({ state: "loading" });
    expect(normalizeGeneratedOutput("create_study_document", {}, { error: "secret" }, complete)).toMatchObject({ state: "error" });
    expect(normalizeGeneratedOutput("present_html_preview", {}, undefined, { type: "incomplete", reason: "error" })).toMatchObject({ state: "error" });
  });
});
