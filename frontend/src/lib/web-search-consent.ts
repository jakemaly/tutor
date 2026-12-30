import { useSyncExternalStore } from "react";

let consentThread: string | undefined;
const submitted = new Map<string, { parentId: string | null; fingerprint: string; allowed: boolean }>();
const storageKey = "web-search-consent-v1";
const limit = 100;

type SubmittedUser = {
  id: string;
  parentId: string | null;
  content: unknown;
  attachments: unknown;
};
type StoredConsent = { key: string; fingerprint: string; parent: string };
const listeners = new Set<() => void>();

function notify() {
  listeners.forEach((listener) => listener());
}

async function digest(value: string): Promise<string> {
  const bytes = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(value));
  return Array.from(new Uint8Array(bytes), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

function readStored(): StoredConsent[] {
  try {
    const value: unknown = JSON.parse(sessionStorage.getItem(storageKey) ?? "[]");
    if (!Array.isArray(value)) return [];
    return value.slice(-limit).filter((item): item is StoredConsent =>
      typeof item?.key === "string" && /^[a-f0-9]{64}$/.test(item.key) &&
      typeof item?.fingerprint === "string" && /^[a-f0-9]{64}$/.test(item.fingerprint) &&
      typeof item?.parent === "string" && /^[a-f0-9]{64}$/.test(item.parent));
  } catch {
    return [];
  }
}

export function setWebSearchConsent(threadId: string | undefined, allowed: boolean) {
  consentThread = allowed ? threadId : undefined;
  notify();
}

export async function takeWebSearchConsent(threadId: string | undefined, user: SubmittedUser | undefined, remoteId?: string): Promise<boolean> {
  if (!threadId) return false;
  const requested = consentThread === threadId;
  if (requested) setWebSearchConsent(undefined, false);
  if (!user?.id) return false;
  const stableThread = remoteId ?? threadId;
  const memoryKey = JSON.stringify([stableThread, user.id]);
  let fingerprint: string;
  try {
    fingerprint = JSON.stringify([user.parentId, user.content, user.attachments]);
  } catch {
    return false;
  }
  const previous = submitted.get(memoryKey);
  if (previous) return previous.fingerprint === fingerprint && previous.allowed;

  let stored: StoredConsent[] = [];
  let record: StoredConsent | undefined;
  try {
    const [key, fingerprintHash, parent] = await Promise.all([
      digest(memoryKey), digest(fingerprint), digest(JSON.stringify([stableThread, user.parentId])),
    ]);
    record = { key, fingerprint: fingerprintHash, parent };
    stored = readStored();
    const existing = stored.find((entry) => entry.key === key);
    if (existing) return existing.fingerprint === fingerprintHash;
  } catch {
    record = undefined;
  }

  const edited = [...submitted.entries()].some(([key, entry]) =>
    JSON.parse(key)[0] === stableThread && entry.parentId === user.parentId) ||
    (record !== undefined && stored.some((entry) => entry.parent === record.parent));
  const allowed = !edited && requested;
  submitted.set(memoryKey, { parentId: user.parentId, fingerprint, allowed });
  if (submitted.size > limit) submitted.delete(submitted.keys().next().value!);
  if (allowed && record) {
    try {
      sessionStorage.setItem(storageKey, JSON.stringify([...stored, record].slice(-limit)));
    } catch {
      return allowed;
    }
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
