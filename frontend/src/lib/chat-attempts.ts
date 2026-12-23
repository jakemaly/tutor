/** Request IDs that let the server record each generation once and link regenerations (#80). */
export interface ChatAttempt {
  request_id: string;
  regenerated_from_message_id?: string;
}

interface ThreadAttempts {
  current?: ChatAttempt;
  /** The latest request failed without a reply the server could finish delivering. */
  undelivered?: ChatAttempt;
  /** Undelivered attempts by the errored message that shows their Retry button. */
  retryable: Map<string, ChatAttempt>;
  next?: { attempt: Partial<ChatAttempt>; at: number };
}

// A click starts its run at once; an older plan belongs to a run that never started.
const PLAN_LIFETIME_MS = 10_000;
// These responses are sent before the server starts a generation.
const NOT_STARTED = new Set([401, 429, 503]);

const threads = new Map<string, ThreadAttempts>();

function forThread(threadId: string): ThreadAttempts {
  let state = threads.get(threadId);
  if (!state) {
    state = { retryable: new Map() };
    threads.set(threadId, state);
  }
  return state;
}

/** Call when a chat request is sent: a planned retry keeps its ID, anything else gets a new one. */
export function takeAttempt(threadId: string): ChatAttempt {
  const state = forThread(threadId);
  const planned =
    state.next && Date.now() - state.next.at < PLAN_LIFETIME_MS ? state.next.attempt : {};
  state.next = undefined;
  state.undelivered = undefined;
  state.current = { request_id: newRequestId(), ...planned };
  return state.current;
}

/** A rejected request never ran, so Retry sends the same attempt again. */
export function noteResponse(threadId: string | undefined, status: number) {
  if (threadId && NOT_STARTED.has(status)) markUndelivered(threadId);
}

/** fetch and body reads reject with TypeError when the connection fails; model errors do not. */
export function noteRequestError(threadId: string | undefined, error: unknown) {
  if (threadId && error instanceof TypeError) markUndelivered(threadId);
}

function markUndelivered(threadId: string) {
  const state = forThread(threadId);
  state.undelivered = state.current;
}

/** Tie the request that just failed to the errored message it left behind. */
export function claimUndelivered(threadId: string | undefined, messageId: string) {
  const state = threadId ? threads.get(threadId) : undefined;
  if (!state?.undelivered) return;
  state.retryable.set(messageId, state.undelivered);
  state.undelivered = undefined;
}

/** Retry on an errored message: resend an undelivered attempt, otherwise replace the reply. */
export function planRetry(threadId: string | undefined, messageId: string) {
  if (!threadId) return;
  const attempt = forThread(threadId).retryable.get(messageId);
  if (attempt) forThread(threadId).next = { attempt, at: Date.now() };
  else planRegenerate(threadId, messageId);
}

/** Regenerate is a new attempt linked to the reply it replaces. */
export function planRegenerate(threadId: string | undefined, messageId: string) {
  if (!threadId) return;
  forThread(threadId).next = {
    attempt: { regenerated_from_message_id: messageId },
    at: Date.now(),
  };
}

function newRequestId(): string {
  if (typeof crypto.randomUUID === "function") return crypto.randomUUID();
  // randomUUID needs a secure context; LAN development over plain HTTP falls back here.
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
}
