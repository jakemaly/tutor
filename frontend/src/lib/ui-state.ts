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

let incognito = false;
const incognitoListeners = new Set<() => void>();

export function getIncognito() {
  return incognito;
}

export function setIncognito(value: boolean) {
  if (incognito === value) return;
  incognito = value;
  incognitoListeners.forEach((listener) => listener());
}

export function subscribeIncognito(listener: () => void) {
  incognitoListeners.add(listener);
  return () => {
    incognitoListeners.delete(listener);
  };
}

export function useIncognito() {
  return useSyncExternalStore(subscribeIncognito, getIncognito, () => false);
}
