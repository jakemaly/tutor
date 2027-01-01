import { expect, it } from "vitest";
import { isDocument, isHtmlPreview, isStudyDeck, isStudyElement } from "./generated-output";

const options = [{ id: "a", label: " True " }, { id: "b", label: "False" }];
const question = { kind: "mcq", question: "Question?", options, correct_option_ids: ["a"] };
const artifact = { url: "/api/artifacts/abc_123", filename: "guide.pdf", format: "pdf", title: "Guide", size: 100, expires_at: 2000000000, outline: [{ heading: "One", blocks: 1 }] };

it.each([
  [isStudyElement, { ...question, kind: "flashcard", options: [options[0]], correct_option_ids: [] }],
  [isStudyElement, { ...question, question: "𝑥".repeat(2000) }],
  [isStudyElement, { ...question, kind: "true_false" }],
  [isStudyElement, { ...question, kind: "multi_select", correct_option_ids: ["a", "b"] }],
  [isStudyDeck, { title: "Deck", elements: [question, question] }],
  [isHtmlPreview, { title: "Diagram", html: "<p>Hi</p>" }],
  [isDocument, artifact],
  [isDocument, { ...artifact, format: "docx" }],
])("%o accepts %o", (guard, value) => expect(guard(value)).toBe(true));

it.each([
  [isStudyElement, { ...question, options: [options[0], options[0]] }],
  [isStudyElement, { ...question, explanation: {} }],
  [isStudyElement, { ...question, kind: ["mcq"] }],
  [isStudyElement, { ...question, correct_option_ids: ["a", "a"] }],
  [isStudyDeck, { title: "Deck", elements: [question, null] }],
  [isHtmlPreview, { title: "Diagram", html: "   " }],
  [isDocument, { ...artifact, url: "https://evil.example/file" }],
  [isDocument, { ...artifact, outline: null }],
  [isDocument, { ...artifact, expires_at: "tomorrow" }],
])("%o rejects malformed %o", (guard, value) => expect(guard(value)).toBe(false));
