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

export const isObject = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === "object" && !Array.isArray(value);
const text = (value: unknown, max: number): value is string =>
  typeof value === "string" && value.trim().length > 0 && Array.from(value).length <= max;

export function isStudyElement(value: unknown): value is StudyElement {
  if (!isObject(value) || typeof value.kind !== "string" || !["flashcard", "mcq", "true_false", "multi_select"].includes(value.kind) ||
      !text(value.question, 2000) || !Array.isArray(value.options) || value.options.length < 1 || value.options.length > 8 ||
      !value.options.every((option: unknown) => isObject(option) && text(option.id, 64) && /^[A-Za-z0-9_-]+$/.test(option.id) && text(option.label, 500)) ||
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

export function isDocument(value: unknown): value is DocumentResult {
  return isObject(value) && typeof value.url === "string" && /^\/api\/artifacts\/[A-Za-z0-9_-]+$/.test(value.url) &&
    text(value.filename, 255) && (value.format === "pdf" || value.format === "docx") && text(value.title, 500) &&
    typeof value.size === "number" && Number.isSafeInteger(value.size) && value.size >= 0 &&
    typeof value.expires_at === "number" && Number.isFinite(value.expires_at) && value.expires_at > 0 &&
    Array.isArray(value.outline) && value.outline.every((item: unknown) => isObject(item) && text(item.heading, 2000) &&
      typeof item.blocks === "number" && Number.isSafeInteger(item.blocks) && item.blocks >= 0);
}

export function isStudyDeck(value: unknown): value is { title: string; elements: StudyElement[] } {
  return isObject(value) && text(value.title, 120) && Array.isArray(value.elements) &&
    value.elements.length >= 2 && value.elements.length <= 20 && value.elements.every(isStudyElement);
}

export function isHtmlPreview(value: unknown): value is { title: string; html: string } {
  return isObject(value) && text(value.title, 120) && text(value.html, 28000);
}
