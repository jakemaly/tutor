import { useSyncExternalStore } from "react";

let consentThread: string | undefined;
const listeners = new Set<() => void>();

function notify() {
  listeners.forEach((listener) => listener());
}

export function setWebSearchConsent(threadId: string | undefined, allowed: boolean) {
  consentThread = allowed ? threadId : undefined;
  notify();
}

export function takeWebSearchConsent(threadId: string | undefined): boolean {
  const allowed = threadId !== undefined && consentThread === threadId;
  if (allowed) {
    consentThread = undefined;
    notify();
  }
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
