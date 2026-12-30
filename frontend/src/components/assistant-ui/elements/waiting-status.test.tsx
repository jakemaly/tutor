import { afterEach, expect, it, vi } from "vitest";
import { cleanup, render, screen } from "@testing-library/react";

vi.mock("@assistant-ui/react", () => ({ useAuiState: (selector: (state: unknown) => unknown) => selector({ message: { id: "message 1", status: { type: "running" }, parts: [] } }) }));

import { AssistantWaiting } from "./activity";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

it("renders the polled request startup telemetry", async () => {
  const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ stage: "loading", request_startup: true, gpu: "NVIDIA L40S", detail: "Loading weights" }) });
  vi.stubGlobal("fetch", fetchMock);
  render(<AssistantWaiting />);
  expect(await screen.findByText("Loading weights")).toBeTruthy();
  expect(screen.getByText("Loading model")).toBeTruthy();
  expect(screen.getByText("GPU: NVIDIA L40S")).toBeTruthy();
  expect(fetchMock).toHaveBeenCalledWith("/api/model-status?message_id=message%201", expect.objectContaining({ signal: expect.any(AbortSignal) }));
});
