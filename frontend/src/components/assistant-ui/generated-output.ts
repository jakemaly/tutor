export type StudyOption = { id: string; label: string };
export type StudyElement = {
  kind: "flashcard" | "mcq" | "true_false" | "multi_select";
  question: string;
  options: StudyOption[];
  correct_option_ids?: string[];
  explanation?: string | null;
};
export type DocumentResult = {
  url: string;
  filename: string;
  format: "pdf" | "docx";
  title: string;
  size: number;
  expires_at: number;
  outline: { heading: string; blocks: number }[];
};
export type GeneratedOutput =
  | { kind: "question"; element: StudyElement }
  | { kind: "deck"; title: string; elements: StudyElement[] }
  | { kind: "html"; title: string; html: string }
  | { kind: "document"; document: DocumentResult };
export type GeneratedTool = "present_study_element" | "present_study_elements" | "present_html_preview" | "create_study_document";
type OutputState = { state: "loading" } | { state: "error" } | { state: "ready"; output: GeneratedOutput };

const object = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === "object" && !Array.isArray(value);
const text = (value: unknown, max: number): value is string =>
  typeof value === "string" && value.trim().length > 0 && Array.from(value).length <= max;

function studyElement(value: unknown): value is StudyElement {
  if (!object(value) || typeof value.kind !== "string" || !["flashcard", "mcq", "true_false", "multi_select"].includes(value.kind) ||
      !text(value.question, 2000) || !Array.isArray(value.options) || value.options.length < 1 || value.options.length > 8 ||
      !value.options.every((option: unknown) => object(option) && text(option.id, 64) && /^[A-Za-z0-9_-]+$/.test(option.id) && text(option.label, 500)) ||
      !(value.explanation == null || (typeof value.explanation === "string" && Array.from(value.explanation).length <= 2000))) return false;
  const ids = value.options.map((option: StudyOption) => option.id);
  const correct = value.correct_option_ids ?? [];
  if (!Array.isArray(correct) || correct.length > 8 || correct.some((id: unknown) => typeof id !== "string" || !ids.includes(id)) ||
      new Set(ids).size !== ids.length || new Set(correct).size !== correct.length) return false;
  if (value.kind === "flashcard") return ids.length === 1 && correct.length === 0;
  if (ids.length < 2 || correct.length === 0) return false;
  if (value.kind === "true_false") {
    const labels = value.options.map((option: StudyOption) => option.label.trim().toLowerCase());
    return ids.length === 2 && labels.includes("true") && labels.includes("false") && correct.length === 1;
  }
  return value.kind === "multi_select" || correct.length === 1;
}

function documentResult(value: unknown): value is DocumentResult {
  return object(value) && typeof value.url === "string" && /^\/api\/artifacts\/[A-Za-z0-9_-]+$/.test(value.url) &&
    text(value.filename, 255) && (value.format === "pdf" || value.format === "docx") && text(value.title, 500) &&
    typeof value.size === "number" && Number.isSafeInteger(value.size) && value.size >= 0 &&
    typeof value.expires_at === "number" && Number.isFinite(value.expires_at) && value.expires_at > 0 &&
    Array.isArray(value.outline) && value.outline.every((item: unknown) => object(item) && text(item.heading, 2000) &&
      typeof item.blocks === "number" && Number.isSafeInteger(item.blocks) && item.blocks >= 0);
}

export function normalizeGeneratedOutput(tool: GeneratedTool, args: unknown, result: unknown, status: { type: string; reason?: string }): OutputState {
  if (status.type === "incomplete" || (object(result) && (result.error || result.presented === false))) return { state: "error" };
  if (status.type === "running") return { state: "loading" };
  if (tool === "create_study_document") return documentResult(result) ? { state: "ready", output: { kind: "document", document: result } } : { state: "error" };
  if (tool === "present_study_element") return studyElement(args) ? { state: "ready", output: { kind: "question", element: args } } : { state: "error" };
  if (!object(args)) return { state: "error" };
  if (tool === "present_study_elements" && text(args.title, 120) && Array.isArray(args.elements) && args.elements.length >= 2 && args.elements.length <= 20 && args.elements.every(studyElement)) {
    return { state: "ready", output: { kind: "deck", title: args.title, elements: args.elements } };
  }
  if (tool === "present_html_preview" && text(args.title, 120) && text(args.html, 28000)) return { state: "ready", output: { kind: "html", title: args.title, html: args.html } };
  return { state: "error" };
}
