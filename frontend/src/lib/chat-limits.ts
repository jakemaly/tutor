import { useSyncExternalStore } from "react";

/** The composer's view of the server's chat limits (#84 contract). */
export type ChatLimit =
  | { reason: "daily_limit"; limit?: number; resetAt: number }
  | { reason: "concurrent_limit" };

interface LimitBody {
  reason?: unknown;
  limit?: unknown;
  reset_at?: unknown;
}

// Same-browser guests keep their limit across reloads and tabs until the UTC reset.
const STORAGE_KEY = "tutor.dailyChatLimit";
// setTimeout's longest delay; a reset is at most a day away, so this only guards bad input.
const MAX_TIMER_MS = 2_147_483_647;

const listeners = new Set<() => void>();
let current: ChatLimit | null = null;
let loaded = false;
let resetTimer: ReturnType<typeof setTimeout> | undefined;

/** Read a rejected `/api/chat` response; returns null when it is not a limit response. */
export function parseLimitResponse(
  status: number,
  body: unknown,
  retryAfter: string | null,
  now = Date.now(),
): ChatLimit | null {
  if (status !== 429 || !body || typeof body !== "object") return null;
  const { reason, limit, reset_at: resetAtText } = body as LimitBody;
  if (reason === "concurrent_limit") return { reason };
  if (reason !== "daily_limit") return null;

  let resetAt = typeof resetAtText === "string" ? Date.parse(resetAtText) : Number.NaN;
  if (Number.isNaN(resetAt) && retryAfter && /^\d+$/.test(retryAfter.trim())) {
    resetAt = now + Number(retryAfter.trim()) * 1000;
  }
  if (Number.isNaN(resetAt)) {
    // No usable time: hold until the next UTC midnight, which is when the server resets.
    const next = new Date(now);
    next.setUTCHours(24, 0, 0, 0);
    resetAt = next.getTime();
  }
  return {
    reason,
    resetAt,
    ...(typeof limit === "number" && Number.isFinite(limit) && limit > 0 ? { limit } : {}),
  };
}

function readStored(now = Date.now()): ChatLimit | null {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const stored = JSON.parse(raw) as { limit?: unknown; resetAt?: unknown };
    if (typeof stored.resetAt !== "number" || stored.resetAt <= now) {
      window.localStorage.removeItem(STORAGE_KEY);
      return null;
    }
    return {
      reason: "daily_limit",
      resetAt: stored.resetAt,
      ...(typeof stored.limit === "number" ? { limit: stored.limit } : {}),
    };
  } catch {
    return null;
  }
}

function writeStored(limit: ChatLimit | null) {
  try {
    if (limit?.reason === "daily_limit") {
      window.localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({ limit: limit.limit, resetAt: limit.resetAt }),
      );
    } else {
      window.localStorage.removeItem(STORAGE_KEY);
    }
  } catch {
    // Storage can be unavailable (private mode); the in-memory limit still applies.
  }
}

function scheduleReset(limit: ChatLimit | null) {
  clearTimeout(resetTimer);
  resetTimer = undefined;
  if (limit?.reason !== "daily_limit") return;
  const delay = Math.min(MAX_TIMER_MS, Math.max(0, limit.resetAt - Date.now()));
  resetTimer = setTimeout(() => {
    if (current === limit) setChatLimit(null);
  }, delay);
}

function publish(limit: ChatLimit | null) {
  current = limit;
  scheduleReset(limit);
  for (const listener of listeners) listener();
}

function ensureLoaded() {
  if (loaded || typeof window === "undefined") return;
  loaded = true;
  const stored = readStored();
  if (stored) publish(stored);
  // Another tab hit or cleared the limit.
  window.addEventListener("storage", (event) => {
    if (event.key === STORAGE_KEY || event.key === null) publish(readStored());
  });
}

export function getChatLimit(): ChatLimit | null {
  ensureLoaded();
  return current;
}

export function setChatLimit(limit: ChatLimit | null) {
  ensureLoaded();
  // A concurrent limit is only about the reply that is running now, so it never replaces a
  // daily limit and is never stored.
  if (limit?.reason === "concurrent_limit" && current?.reason === "daily_limit") return;
  if (limit?.reason === "daily_limit" || current?.reason === "daily_limit") writeStored(limit);
  publish(limit);
}

/** A new attempt replaces an earlier "a reply is already running" notice. */
export function clearConcurrentLimit() {
  if (getChatLimit()?.reason === "concurrent_limit") setChatLimit(null);
}

export function subscribeChatLimit(listener: () => void) {
  ensureLoaded();
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** Feed every `/api/chat` response here before the runtime reads its body. */
export async function recordChatResponse(response: Response) {
  if (response.ok) {
    // A response to an earlier request can arrive after a daily-limit rejection in another tab.
    if (getChatLimit()?.reason === "concurrent_limit") setChatLimit(null);
    return;
  }
  if (response.status !== 429) return;
  let body: unknown;
  try {
    // Clone so the runtime can still read the original body for the message's error popup.
    body = await response.clone().json();
  } catch {
    return;
  }
  const limit = parseLimitResponse(response.status, body, response.headers.get("Retry-After"));
  if (limit) setChatLimit(limit);
}

/**
 * Fallback for a daily limit seen only as a message error (`Status 429: {...}`). Concurrent
 * limits are ignored here because an old errored message may be reopened long after.
 */
export function recordChatError(error: unknown) {
  const raw = typeof error === "object" && error ? (error as { message?: unknown }).message : error;
  const message = typeof raw === "string" ? raw : undefined;
  const match = message ? /^Status 429: ([\s\S]*)$/.exec(message.trim()) : null;
  if (!match) return;
  let body: unknown;
  try {
    body = JSON.parse(match[1]);
  } catch {
    return;
  }
  const limit = parseLimitResponse(429, body, null);
  if (limit?.reason !== "daily_limit" || limit.resetAt <= Date.now()) return;
  const known = getChatLimit();
  if (known?.reason === "daily_limit" && known.resetAt === limit.resetAt) return;
  setChatLimit(limit);
}

export function useChatLimit(): ChatLimit | null {
  return useSyncExternalStore(subscribeChatLimit, getChatLimit, () => null);
}

export function useDailyLimitReached(): boolean {
  return useChatLimit()?.reason === "daily_limit";
}
