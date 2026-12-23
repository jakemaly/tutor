import { afterEach, expect, it, vi } from "vitest";
import {
  claimUndelivered,
  noteRequestError,
  noteResponse,
  planRegenerate,
  planRetry,
  takeAttempt,
} from "../src/lib/chat-attempts";

let count = 0;
const newThread = () => `thread-${count++}`;

afterEach(() => vi.useRealTimers());

it("gives each send its own ID", () => {
  const thread = newThread();
  const first = takeAttempt(thread);
  expect(takeAttempt(thread).request_id).not.toBe(first.request_id);
  expect(first.regenerated_from_message_id).toBeUndefined();
});

it("links a regeneration to the replaced reply under a new ID", () => {
  const thread = newThread();
  const first = takeAttempt(thread);
  planRegenerate(thread, "reply-a");
  const second = takeAttempt(thread);
  expect(second.request_id).not.toBe(first.request_id);
  expect(second.regenerated_from_message_id).toBe("reply-a");
  expect(takeAttempt(thread).regenerated_from_message_id).toBeUndefined();
});

it("reuses the ID and lineage when the connection failed", () => {
  const thread = newThread();
  planRegenerate(thread, "reply-a");
  const lost = takeAttempt(thread);
  noteRequestError(thread, new TypeError("Failed to fetch"));
  claimUndelivered(thread, "errored");
  planRetry(thread, "errored");
  expect(takeAttempt(thread)).toEqual(lost);
});

it("keeps the ID across a retry that was rejected as busy", () => {
  const thread = newThread();
  const lost = takeAttempt(thread);
  noteRequestError(thread, new TypeError("network error"));
  claimUndelivered(thread, "errored-1");
  planRetry(thread, "errored-1");
  takeAttempt(thread);
  noteResponse(thread, 429);
  claimUndelivered(thread, "errored-2");
  planRetry(thread, "errored-2");
  expect(takeAttempt(thread).request_id).toBe(lost.request_id);
});

it.each([409, 422])("starts a new attempt after a %i response", (status) => {
  const thread = newThread();
  const first = takeAttempt(thread);
  noteResponse(thread, status);
  noteRequestError(thread, new Error(`Status ${status}: {}`));
  claimUndelivered(thread, "errored");
  planRetry(thread, "errored");
  expect(takeAttempt(thread).request_id).not.toBe(first.request_id);
});

it("treats Retry after a model failure as a linked new attempt", () => {
  const thread = newThread();
  const failed = takeAttempt(thread);
  noteRequestError(thread, new Error("The model request failed."));
  claimUndelivered(thread, "errored");
  planRetry(thread, "errored");
  const retry = takeAttempt(thread);
  expect(retry.request_id).not.toBe(failed.request_id);
  expect(retry.regenerated_from_message_id).toBe("errored");
});

it("does not mix up threads or leak a plan whose run never started", () => {
  const [one, two] = [newThread(), newThread()];
  vi.useFakeTimers();
  planRegenerate(one, "reply-a");
  expect(takeAttempt(two).regenerated_from_message_id).toBeUndefined();
  vi.advanceTimersByTime(60_000);
  expect(takeAttempt(one).regenerated_from_message_id).toBeUndefined();
});
