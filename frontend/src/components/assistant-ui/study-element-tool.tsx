import { ErrorState } from "@/components/error-state";
import type { ToolCallMessagePartComponent } from "@assistant-ui/react";
import { SafeContentFrame } from "safe-content-frame";
import { useEffect, useId, useRef, useState, type FC } from "react";
import { normalizeGeneratedOutput, type GeneratedOutput, type GeneratedTool, type StudyElement } from "./generated-output";
import { DocumentContent } from "./elements/document-content";

const htmlFrame = new SafeContentFrame("socratic-ai-tutor");
type RecordInteraction = (input: { type: "action"; payload: unknown }) => Promise<void>;

const StudyItem: FC<{
  element: StudyElement;
  recordInteraction?: RecordInteraction;
  elementIndex: number;
}> = ({ element, recordInteraction, elementIndex }) => {
  const id = useId();
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [flipped, setFlipped] = useState(false);
  const [graded, setGraded] = useState<boolean | null>(null);
  const [submissionError, setSubmissionError] = useState<string | null>(null);
  const [savingAnswer, setSavingAnswer] = useState(false);
  const isMultiSelect = element.kind === "multi_select";
  const correctIds = element.correct_option_ids ?? [];

  const toggleOption = (optionId: string) => {
    setSelectedIds((selected) => {
      if (isMultiSelect) {
        return selected.includes(optionId)
          ? selected.filter((item) => item !== optionId)
          : [...selected, optionId];
      }
      return selected.includes(optionId) ? [] : [optionId];
    });
  };

  const submitAnswer = async () => {
    if (!selectedIds.length || graded !== null) return;
    setSavingAnswer(true);
    setSubmissionError(null);
    try {
      if (!recordInteraction) {
        throw new Error("Your answer could not be saved to this conversation.");
      }
      await recordInteraction({
        type: "action",
        payload: {
          study_element_index: elementIndex,
          selected_option_ids: selectedIds,
        },
      });
    } catch {
      setSubmissionError("Check your connection and try again.");
      return;
    } finally {
      setSavingAnswer(false);
    }
    const selected = new Set(selectedIds);
    setGraded(
      selected.size === correctIds.length &&
        correctIds.every((optionId) => selected.has(optionId)),
    );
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
      {submissionError && <ErrorState title="Could not save your answer." detail={submissionError} />}
    </div>
  );
};

const StudyDeck: FC<{ title: string; elements: StudyElement[]; recordInteraction?: RecordInteraction }> = ({ title, elements, recordInteraction }) => {
  const [activeIndex, setActiveIndex] = useState(0);
  return <>
    <header className="generated-output-header"><h3>{title}</h3><span aria-live="polite">Card {activeIndex + 1} of {elements.length}</span></header>
    {elements.map((element, index) => <div key={`${index}-${element.question}`} hidden={activeIndex !== index}>
      <StudyItem element={element} recordInteraction={recordInteraction} elementIndex={index} />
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
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const controller = new AbortController();
    let activeFrame: Awaited<ReturnType<typeof htmlFrame.renderHtml>> | undefined;
    let active = true;
    setError(false);
    htmlFrame.renderHtml(html, container, { signal: controller.signal }).then(async (frame) => {
      if (!active) { frame.dispose(); return; }
      activeFrame = frame;
      frame.iframe.title = title;
      await frame.fullyLoadedPromiseWithTimeout(10_000);
    }).catch(() => { if (active && !controller.signal.aborted) setError(true); });
    return () => { active = false; controller.abort(); activeFrame?.dispose(); };
  }, [html, title]);
  return <>
    <header className="generated-output-header"><h3>{title}</h3></header>
    <div ref={containerRef} className="html-preview-frame" aria-label={`${title} isolated HTML preview`} />
    {error && <ErrorState title="Could not load the preview." detail="Try again." />}
  </>;
};

const OutputContent: FC<{ output: GeneratedOutput; recordInteraction?: RecordInteraction }> = ({ output, recordInteraction }) => {
  switch (output.kind) {
    case "question": return <StudyItem element={output.element} recordInteraction={recordInteraction} elementIndex={0} />;
    case "deck": return <StudyDeck title={output.title} elements={output.elements} recordInteraction={recordInteraction} />;
    case "html": return <HtmlPreview title={output.title} html={output.html} />;
    case "document": return <DocumentContent result={output.document} />;
  }
};

export const GeneratedToolView: FC<{ tool: GeneratedTool; args: unknown; result: unknown; status: { type: string; reason?: string }; recordInteraction?: RecordInteraction }> = ({ tool, args, result, status, recordInteraction }) => {
  const normalized = normalizeGeneratedOutput(tool, args, result, status);
  return <section className="generated-output">
    {normalized.state === "loading" ? <p className="study-tool-status" role="status">Preparing…</p> :
      normalized.state === "error" ? <ErrorState title="Could not display this content." detail="Ask the tutor to recreate it." /> :
      <OutputContent output={normalized.output} recordInteraction={recordInteraction} />}
  </section>;
};

function toolRenderer(tool: GeneratedTool): ToolCallMessagePartComponent {
  return ({ args, result, status, isError, unstable_recordInteraction }) => <GeneratedToolView tool={tool} args={args} result={result} status={isError ? { type: "incomplete" } : status} recordInteraction={unstable_recordInteraction} />;
}
export const StudyElementTool = toolRenderer("present_study_element");
export const StudySetTool = toolRenderer("present_study_elements");
export const HtmlPreviewTool = toolRenderer("present_html_preview");
export const DocumentCard = toolRenderer("create_study_document");
