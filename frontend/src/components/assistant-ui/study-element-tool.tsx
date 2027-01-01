import { ErrorState } from "@/components/error-state";
import type { ToolCallMessagePartComponent, ToolCallMessagePartProps } from "@assistant-ui/react";
import { SafeContentFrame } from "safe-content-frame";
import { useEffect, useId, useRef, useState, type FC, type ReactNode } from "react";
import { isDocument, isHtmlPreview, isObject, isStudyDeck, isStudyElement, type StudyElement } from "./generated-output";
import { DocumentContent } from "./elements/document-content";

const htmlFrame = new SafeContentFrame("socratic-ai-tutor");
type Interactions = ToolCallMessagePartProps["unstable_interactions"];
type RecordInteraction = (input: { type: "action"; payload: unknown }) => Promise<void>;

function savedAnswer(interactions: Interactions, elementIndex: number): string[] {
  const payload = [...(interactions?.entries ?? [])].reverse().find((entry) =>
    entry.type === "action" && entry.payload.study_element_index === elementIndex)?.payload;
  const ids = isObject(payload) ? payload.selected_option_ids : undefined;
  return Array.isArray(ids) ? ids.map(String) : [];
}

const StudyItem: FC<{
  element: StudyElement;
  interactions?: Interactions;
  recordInteraction?: RecordInteraction;
  elementIndex: number;
}> = ({ element, interactions, recordInteraction, elementIndex }) => {
  const id = useId();
  const [selectedIds, setSelectedIds] = useState(() => savedAnswer(interactions, elementIndex));
  const [flipped, setFlipped] = useState(false);
  const [saveFailed, setSaveFailed] = useState(false);
  const [savingAnswer, setSavingAnswer] = useState(false);
  const isMultiSelect = element.kind === "multi_select";
  const correctIds = element.correct_option_ids ?? [];
  const isCorrect = () =>
    selectedIds.length === correctIds.length && correctIds.every((optionId) => selectedIds.includes(optionId));
  const [graded, setGraded] = useState<boolean | null>(() => selectedIds.length ? isCorrect() : null);

  const toggleOption = (optionId: string) => {
    setSelectedIds((selected) => {
      if (!isMultiSelect) return [optionId];
      return selected.includes(optionId)
        ? selected.filter((item) => item !== optionId)
        : [...selected, optionId];
    });
  };

  const submitAnswer = async () => {
    setSavingAnswer(true);
    setSaveFailed(false);
    try {
      if (!recordInteraction) throw new Error();
      await recordInteraction({
        type: "action",
        payload: {
          study_element_index: elementIndex,
          selected_option_ids: selectedIds,
        },
      });
    } catch {
      setSaveFailed(true);
      return;
    } finally {
      setSavingAnswer(false);
    }
    setGraded(isCorrect());
  };

  if (element.kind === "flashcard") {
    return (
      <button
        type="button"
        className={`study-flashcard${flipped ? " is-flipped" : ""}`}
        aria-label={
          flipped
            ? `Answer: ${element.options[0].label}. Show flashcard question`
            : `Question: ${element.question}. Reveal flashcard answer`
        }
        aria-pressed={flipped}
        onClick={() => setFlipped((value) => !value)}
      >
        <span className="study-flashcard-inner">
          <span className="study-flashcard-face" aria-hidden={flipped}>
            <span>{element.question}</span>
            <span className="study-element-hint">Select to reveal the answer</span>
          </span>
          <span className="study-flashcard-face study-flashcard-back" aria-hidden={!flipped}>
            <span>{element.options[0].label}</span>
            <span className="study-element-hint">Select to see the question</span>
          </span>
        </span>
      </button>
    );
  }

  return (
    <div className="study-item">
      <fieldset className="study-question">
        <legend>{element.question}</legend>
        {isMultiSelect && (
          <span className="study-element-hint">Select all that apply</span>
        )}
        {element.options.map((option, index) => {
          const optionId = `${id}-${index}`;
          return (
            <label className="study-option" key={option.id} htmlFor={optionId}>
              <input
                id={optionId}
                type={isMultiSelect ? "checkbox" : "radio"}
                name={id}
                value={option.id}
                checked={selectedIds.includes(option.id)}
                disabled={graded !== null || savingAnswer}
                onChange={() => toggleOption(option.id)}
              />
              <span>{option.label}</span>
            </label>
          );
        })}
      </fieldset>
      <button
        type="button"
        className="generated-action generated-action-primary"
        disabled={!selectedIds.length || graded !== null || savingAnswer}
        onClick={submitAnswer}
      >
        {graded === null ? (savingAnswer ? "Saving answer…" : "Check answer") : "Answer checked"}
      </button>
      {graded !== null && (
        <div
          className={`study-feedback${graded ? " is-correct" : " is-incorrect"}`}
          role="status"
        >
          <strong>{graded ? "Correct!" : "Not quite."}</strong>
          {!graded && (
            <p>
              Correct answer:{" "}
              {element.options
                .filter((option) => correctIds.includes(option.id))
                .map((option) => option.label)
                .join(", ")}
            </p>
          )}
          {element.explanation && <p>{element.explanation}</p>}
        </div>
      )}
      {saveFailed && <ErrorState title="Could not save your answer." detail="Check your connection and try again." />}
    </div>
  );
};

const StudyDeck: FC<{ title: string; elements: StudyElement[]; interactions?: Interactions; recordInteraction?: RecordInteraction }> = ({ title, elements, interactions, recordInteraction }) => {
  const [activeIndex, setActiveIndex] = useState(0);
  return <>
    <header className="generated-output-header"><h3>{title}</h3><span aria-live="polite">Card {activeIndex + 1} of {elements.length}</span></header>
    {elements.map((element, index) => <div key={`${index}-${element.question}`} hidden={activeIndex !== index}>
      <StudyItem element={element} interactions={interactions} recordInteraction={recordInteraction} elementIndex={index} />
    </div>)}
    <nav className="study-set-navigation" aria-label="Study set cards">
      <button className="generated-action" type="button" disabled={activeIndex === 0} onClick={() => setActiveIndex((value) => value - 1)}>Previous</button>
      <button className="generated-action" type="button" disabled={activeIndex === elements.length - 1} onClick={() => setActiveIndex((value) => value + 1)}>Next</button>
    </nav>
  </>;
};

const HtmlPreview: FC<{ title: string; html: string }> = ({ title, html }) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const [error, setError] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const controller = new AbortController();
    const { signal } = controller;
    setError(false);
    htmlFrame.renderHtml(html, container, { signal }).then(async (frame) => {
      if (signal.aborted) { frame.dispose(); return; }
      signal.addEventListener("abort", frame.dispose);
      frame.iframe.title = title;
      await frame.fullyLoadedPromiseWithTimeout(10_000);
    }).catch(() => { if (!signal.aborted) setError(true); });
    return () => controller.abort();
  }, [html, title, attempt]);
  return <>
    <header className="generated-output-header"><h3>{title}</h3></header>
    <div ref={containerRef} className="html-preview-frame" aria-label={`${title} isolated HTML preview`} />
    {error && <ErrorState title="Could not load the preview." detail="Try again." onRetry={() => setAttempt((current) => current + 1)} />}
  </>;
};

function generatedTool(render: (args: unknown, result: unknown, record?: RecordInteraction, interactions?: Interactions) => ReactNode): ToolCallMessagePartComponent {
  return ({ args, result, status, isError, unstable_recordInteraction, unstable_interactions }) => {
    const failed = isError || status.type === "incomplete" || (isObject(result) && (result.error || result.presented === false));
    const loading = !failed && status.type === "running";
    const content = !failed && !loading && render(args, result, unstable_recordInteraction, unstable_interactions);
    return <section className="generated-output">
      {loading ? <p className="study-tool-status" role="status">Preparing…</p> :
        content || <ErrorState title="Could not display this content." detail="Ask the tutor to recreate it." />}
    </section>;
  };
}
export const StudyElementTool = generatedTool((args, _result, record, interactions) => isStudyElement(args) && <StudyItem element={args} interactions={interactions} recordInteraction={record} elementIndex={0} />);
export const StudySetTool = generatedTool((args, _result, record, interactions) => isStudyDeck(args) && <StudyDeck title={args.title} elements={args.elements} interactions={interactions} recordInteraction={record} />);
export const HtmlPreviewTool = generatedTool((args) => isHtmlPreview(args) && <HtmlPreview title={args.title} html={args.html} />);
export const DocumentCard = generatedTool((_args, result) => isDocument(result) && <DocumentContent result={result} />);
