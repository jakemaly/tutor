import { useSyncExternalStore } from "react";

let whiteboardOpen = false;
const whiteboardListeners = new Set<() => void>();

export function getWhiteboardOpen() {
  return whiteboardOpen;
}

export function setWhiteboardOpen(open: boolean) {
  if (whiteboardOpen === open) return;
  whiteboardOpen = open;
  whiteboardListeners.forEach((listener) => listener());
}

export function subscribeWhiteboardOpen(listener: () => void) {
  whiteboardListeners.add(listener);
  return () => {
    whiteboardListeners.delete(listener);
  };
}

export function useWhiteboardOpen() {
  return useSyncExternalStore(
    subscribeWhiteboardOpen,
    getWhiteboardOpen,
    () => false,
  );
}

const incognitoIds = new Set<string>();
const incognitoListeners = new Set<() => void>();
let incognitoVersion = 0;

export function markIncognito(id: string) {
  if (incognitoIds.has(id)) return;
  incognitoIds.add(id);
  incognitoVersion++;
  incognitoListeners.forEach((listener) => listener());
}

export function isIncognitoId(id: string | undefined) {
  return !!id && incognitoIds.has(id);
}

export function unmarkIncognito(id: string) {
  if (!incognitoIds.delete(id)) return;
  incognitoVersion++;
  incognitoListeners.forEach((listener) => listener());
}

export function subscribeIncognitoIds(listener: () => void) {
  incognitoListeners.add(listener);
  return () => {
    incognitoListeners.delete(listener);
  };
}

export function useIncognitoVersion() {
  return useSyncExternalStore(
    subscribeIncognitoIds,
    () => incognitoVersion,
    () => 0,
  );
}
