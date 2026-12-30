import { useSyncExternalStore } from "react";

let consentThread: string | undefined;
let submittedThread: string | undefined;
const submitted = new Map<string, { parentId: string | null; fingerprint: string; allowed: boolean }>();

type SubmittedUser = {
  id: string;
  parentId: string | null;
  content: unknown;
  attachments: unknown;
};
const listeners = new Set<() => void>();

function notify() {
  listeners.forEach((listener) => listener());
}

export function setWebSearchConsent(threadId: string | undefined, allowed: boolean) {
  consentThread = allowed ? threadId : undefined;
  if (threadId === undefined) {
    submittedThread = undefined;
    submitted.clear();
  }
  notify();
}

export function takeWebSearchConsent(threadId: string | undefined, user: SubmittedUser | undefined): boolean {
  if (!threadId || !user?.id) return false;
  if (submittedThread !== threadId) {
    submitted.clear();
    submittedThread = threadId;
  }

  let fingerprint: string;
  try {
    fingerprint = JSON.stringify([user.parentId, user.content, user.attachments]);
  } catch {
    return false;
  }
  const previous = submitted.get(user.id);
  if (previous) {
    if (previous.fingerprint !== fingerprint) {
      submitted.set(user.id, { parentId: user.parentId, fingerprint, allowed: false });
      return false;
    }
    return previous.allowed;
  }

  const edited = [...submitted.values()].some((entry) => entry.parentId === user.parentId);
  const allowed = !edited && consentThread === threadId;
  if (consentThread === threadId) {
    consentThread = undefined;
    notify();
  }
  submitted.set(user.id, { parentId: user.parentId, fingerprint, allowed });
  return allowed;
}

export function useWebSearchConsent(threadId: string | undefined): boolean {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => threadId !== undefined && consentThread === threadId,
    () => false,
  );
}
