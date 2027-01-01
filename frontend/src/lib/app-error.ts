import { createStore } from "./store";

export type AppError = "session" | "list" | "storage" | "new-chat" | "microphone";

export const { get: getAppError, set: reportAppError, use: useAppError } = createStore<AppError | null>(null);

export function clearAppError(error: AppError) {
  if (getAppError() === error) reportAppError(null);
}
