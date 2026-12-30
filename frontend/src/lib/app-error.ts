export type AppError = "session" | "list" | "storage" | "new-chat";

let current: AppError | null = null;
const listeners = new Set<() => void>();

export function reportAppError(error: AppError | null) {
  current = error;
  listeners.forEach((listener) => listener());
}

export function clearAppError(error: AppError) {
  if (current === error) reportAppError(null);
}

export function getAppError() {
  return current;
}

export function subscribeAppError(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}
