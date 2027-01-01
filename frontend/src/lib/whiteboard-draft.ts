export const draftStore = new Map<string, { prompt: string; files: File[] }>();

export function deleteWhiteboardDraft(threadId: string) {
  draftStore.delete(threadId);
}
