// @vitest-environment jsdom
import React from "react";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { backendToolToolkit } from "../src/components/assistant-ui/study-element-tool";

afterEach(cleanup);

const StudyElementTool = backendToolToolkit.present_study_element.render;

describe("study element accessibility and validation", () => {
  it("includes the visible flashcard face in its accessible name", () => {
    render(
      <StudyElementTool
        {...({
          args: {
            kind: "flashcard",
            question: "What is mitosis?",
            options: [{ id: "answer", label: "Cell division" }],
          },
          status: { type: "complete" },
        } as never)}
      />,
    );

    const card = screen.getByRole("button", {
      name: "Question: What is mitosis?. Reveal flashcard answer",
    });
    fireEvent.click(card);
    expect(
      screen.getByRole("button", {
        name: "Answer: Cell division. Show flashcard question",
      }),
    ).toBeTruthy();
  });

  it("accepts true/false option labels padded with whitespace", () => {
    render(
      <StudyElementTool
        {...({
          args: {
            kind: "true_false",
            question: "Plants have mitochondria.",
            options: [
              { id: "true", label: " True " },
              { id: "false", label: "False " },
            ],
            correct_option_ids: ["true"],
          },
          status: { type: "complete" },
        } as never)}
      />,
    );

    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.getByText((text) => text.trim() === "True")).toBeTruthy();
  });

  it("records the selected answer on the tool call before grading it", async () => {
    const recordInteraction = vi.fn().mockResolvedValue(undefined);
    render(
      <StudyElementTool
        {...({
          args: {
            kind: "mcq",
            question: "Where does photosynthesis occur?",
            options: [
              { id: "a", label: "Chloroplast" },
              { id: "b", label: "Mitochondrion" },
            ],
            correct_option_ids: ["a"],
          },
          status: { type: "complete" },
          unstable_recordInteraction: recordInteraction,
        } as never)}
      />,
    );

    fireEvent.click(screen.getByRole("radio", { name: "Mitochondrion" }));
    fireEvent.click(screen.getByRole("button", { name: "Check answer" }));

    await waitFor(() => {
      expect(recordInteraction).toHaveBeenCalledWith({
        type: "action",
        payload: {
          study_element_index: 0,
          selected_option_ids: ["b"],
        },
      });
    });
    expect(await screen.findByText("Not quite.")).toBeTruthy();
  });
});
