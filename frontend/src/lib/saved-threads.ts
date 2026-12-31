import { createAssistantStream } from "assistant-stream";
import { clearAppError, reportAppError } from "./app-error";
import { isIncognitoId } from "./ui-state";
import {
  createSimpleTitleAdapter,
  type RemoteThreadListAdapter,
  type ThreadHistoryAdapter,
} from "@assistant-ui/react";

type ThreadList = Awaited<ReturnType<RemoteThreadListAdapter["list"]>>;
type ThreadMetadata = ThreadList["threads"][number];
type History = Awaited<ReturnType<ThreadHistoryAdapter["load"]>>;
type HistoryItem = Parameters<ThreadHistoryAdapter["append"]>[0];
type TitleMessages = Parameters<RemoteThreadListAdapter["generateTitle"]>[1];

let guestReady: Promise<void> | undefined;
const titleGenerator = createSimpleTitleAdapter();

export function ensureGuest() {
  // First-time requests share one initialization so they all use the same guest cookie.
  guestReady ??= fetch("/api/session", { cache: "no-store" })
    .then((response) => {
      if (!response.ok) throw new Error("Could not start your guest session. Please try again.");
      clearAppError("session");
    })
    .catch((error: unknown) => {
      guestReady = undefined;
      reportAppError("session");
      throw error;
    });
  return guestReady;
}

/** Forget the cached session so the next request renews the guest's signed credential. */
export function resetGuest() {
  guestReady = undefined;
}

async function request(path: string, method = "GET", body?: object) {
  await ensureGuest();
  try {
    const response = await fetch(`/api/threads${path}`, {
      method,
      cache: "no-store",
      ...(body ? { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {}),
    });
    if (!response.ok) throw new Error();
    return response;
  } catch {
    reportAppError(path === "" && method === "GET" ? "list" : "storage");
    throw new Error("Could not access your saved conversation. Please try again.");
  }
}

async function readStoredJson<T>(response: Response, error: "storage" | "list" = "storage"): Promise<T> {
  try {
    return await response.json() as T;
  } catch {
    reportAppError(error);
    throw new Error("Could not access your saved conversation. Please try again.");
  }
}

function hydrateThread(thread: ThreadMetadata): ThreadMetadata {
  return {
    ...thread,
    lastMessageAt: thread.lastMessageAt ? new Date(thread.lastMessageAt) : undefined,
  };
}

export class SavedThreadListAdapter implements RemoteThreadListAdapter {
  async list() {
    const result = await readStoredJson<ThreadList>(await request(""), "list");
    if (!result || !Array.isArray(result.threads)) {
      reportAppError("list");
      throw new Error("Could not access your saved conversation. Please try again.");
    }
    clearAppError("list");
    return { threads: result.threads.map(hydrateThread) };
  }

  async initialize(id: string) {
    if (isIncognitoId(id)) return { remoteId: id };
    return readStoredJson<Awaited<ReturnType<RemoteThreadListAdapter["initialize"]>>>(await request("", "POST", { id }));
  }

  async fetch(id: string): Promise<ThreadMetadata> {
    if (isIncognitoId(id)) return { remoteId: id, title: "New Chat", status: "regular" as const };
    return hydrateThread(await readStoredJson<ThreadMetadata>(await request(`/${id}`)));
  }

  async rename(id: string, title: string) {
    if (isIncognitoId(id)) return;
    await request(`/${id}`, "PATCH", { title });
  }

  async archive(id: string) {
    if (isIncognitoId(id)) return;
    await request(`/${id}`, "PATCH", { status: "archived" });
  }

  async unarchive(id: string) {
    if (isIncognitoId(id)) return;
    await request(`/${id}`, "PATCH", { status: "regular" });
  }

  async delete(id: string) {
    if (isIncognitoId(id)) return;
    await request(`/${id}`, "DELETE");
  }

  async generateTitle(id: string, messages: TitleMessages) {
    if (isIncognitoId(id)) return createAssistantStream((controller) => controller.appendText("")); 
    const title = (await titleGenerator.generateTitle(messages)).slice(0, 300);
    await request(`/${id}`, "PATCH", { title, title_if_empty: true });
    return createAssistantStream((controller) => controller.appendText(title));
  }
}

export class SavedThreadHistoryAdapter implements ThreadHistoryAdapter {
  constructor(
    private readonly getThreadId: () => string | undefined,
    private readonly initialize: () => Promise<string>,
  ) {}

  async load(): Promise<History> {
    const id = this.getThreadId();
    if (!id || isIncognitoId(id)) return { messages: [] };
    const history = await readStoredJson<History>(await request(`/${id}/history`));
    return {
      ...history,
      messages: history.messages.map((item) => ({
        ...item,
        message: { ...item.message, createdAt: new Date(item.message.createdAt) },
      })),
    };
  }

  async append(item: HistoryItem) {
    await this.change({ operation: "append", item });
  }

  async update(item: HistoryItem) {
    await this.change({ operation: "update", item });
  }

  async delete(items: HistoryItem[]) {
    await this.change({ operation: "delete", ids: items.map(({ message }) => message.id) });
  }

  async unstable_copy(
    branch: Parameters<NonNullable<ThreadHistoryAdapter["unstable_copy"]>>[0],
    messageIds: Parameters<NonNullable<ThreadHistoryAdapter["unstable_copy"]>>[1],
  ) {
    await Promise.all(
      messageIds.map(async (messageId) => {
        const index = branch.findIndex((message) => message.id === messageId);
        if (index < 0) throw new Error("Could not save an updated conversation message.");
        await this.update({
          message: branch[index],
          parentId: index === 0 ? null : branch[index - 1].id,
        });
      }),
    );
  }

  private async change(body: object) {
    // The first append can run before the remote ID has propagated to the view.
    const id = this.getThreadId() ?? await this.initialize();
    if (isIncognitoId(id)) return;
    await request(`/${id}/history`, "PATCH", body);
  }
}
