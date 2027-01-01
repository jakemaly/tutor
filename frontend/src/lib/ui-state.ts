import { createStore } from "./store";

export const { set: setIncognito, use: useIncognito } = createStore(false);

export function leaveChat(stopDictation: () => void) {
  setIncognito(false);
  try { stopDictation(); } catch { return; }
}
