import { expect, it, vi } from "vitest";

vi.mock("@/lib/saved-threads", () => ({ ensureGuest: async () => {} }));

it("shows help and records an assisted answer", async () => {
  const { fireEvent, render, waitFor } = await import("@testing-library/react/pure");
  const { default: LearningPanel } = await import("./LearningPanel");
  const fetcher = vi.fn(async (url: string) => {
    if (url.endsWith("/help")) return { ok: true, json: async () => ({ hint: "Subtract 3." }) };
    if (url.endsWith("/attempts")) return { ok: true, json: async () => ({ correct: true, assisted: true }) };
    return { ok: true, json: async () => ({ history: [], recommendation: { item: { id: "linear-1", prompt: "Solve 2x + 3 = 11" }, reason: "Try an equation." } }) };
  });
  vi.stubGlobal("fetch", fetcher);
  const screen = render(<LearningPanel />);
  await screen.findByText("Solve 2x + 3 = 11");
  fireEvent.click(screen.getByText("Help"));
  await screen.findByText("Subtract 3.");
  fireEvent.change(screen.getByLabelText("Answer"), { target: { value: "4" } });
  fireEvent.click(screen.getByText("Submit"));
  await waitFor(() => expect(screen.getByRole("status").textContent).toContain("Help used"));
  fireEvent.click(screen.getByText("Practice progress"));
  expect(screen.getByLabelText("Help used: 1")).toHaveProperty("value", 1);
  expect(screen.getByLabelText("First unaided: 0")).toHaveProperty("value", 0);
  expect(screen.getByLabelText("Skipped: 0")).toHaveProperty("value", 0);
  expect(fetcher).toHaveBeenCalledWith("/api/learning/attempts", expect.objectContaining({ method: "POST" }));
  screen.unmount();
  vi.unstubAllGlobals();
});
