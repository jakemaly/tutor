import type {
  Attachment,
  AttachmentAdapter,
  CompleteAttachment,
  PendingAttachment,
} from "@assistant-ui/react";

import { ensureGuest } from "./saved-threads";

type UploadAttachment = PendingAttachment & { sourceId?: string };

export const MAX_FILE_SIZE = 4 * 1024 * 1024;
const ACCEPTED_TYPES = new Set([
  "application/pdf",
  "image/jpeg",
  "image/png",
  "image/webp",
]);
const activeUploads = new Map<string, XMLHttpRequest>();

async function* uploadFile(file: File, id: string, signal?: AbortSignal): AsyncGenerator<number> {
  await ensureGuest();
  signal?.throwIfAborted();
  const request = new XMLHttpRequest();
  activeUploads.set(id, request);
  let progress = 0;
  let lastYielded = 0;
  let finished = false;
  let failure: Error | undefined;
  let wake = () => {};
  const notify = () => wake();

  request.open("PUT", `/api/attachments/${id}`);
  request.setRequestHeader("Content-Type", file.type);
  request.setRequestHeader("X-File-Name", encodeURIComponent(file.name));
  request.upload.onprogress = (event) => {
    if (event.lengthComputable) {
      progress = Math.min(99, Math.round((event.loaded / event.total) * 100));
      notify();
    }
  };
  request.onload = () => {
    activeUploads.delete(id);
    if (request.status >= 200 && request.status < 300) {
      progress = 100;
    } else {
      const message = request.status === 413
        ? "Attachments must be 4 MiB or smaller."
        : request.status === 415 || request.status === 422
          ? "Could not upload this file. Choose a valid PDF, JPEG, PNG, or WebP file."
          : "Upload failed. Remove the file and try again.";
      failure = new Error(message);
    }
    finished = true;
    notify();
  };
  request.onerror = () => {
    activeUploads.delete(id);
    failure = new Error("Upload failed. Check your connection.");
    finished = true;
    notify();
  };
  request.onabort = () => {
    activeUploads.delete(id);
    failure = new Error("Upload was cancelled.");
    finished = true;
    notify();
  };
  const abort = () => request.abort();
  signal?.addEventListener("abort", abort, { once: true });
  request.send(file);

  while (!finished || progress > lastYielded) {
    if (progress > lastYielded) {
      lastYielded = progress;
      yield progress;
      continue;
    }
    if (!finished) await new Promise<void>((resolve) => (wake = resolve));
  }
  signal?.removeEventListener("abort", abort);
  if (failure) throw failure;
}

export const attachmentAdapter = {
  accept: "application/pdf,image/jpeg,image/png,image/webp",

  async *add({ file }) {
    const id = crypto.randomUUID();
    const type = file.type.startsWith("image/") ? "image" : "document";
    const base: UploadAttachment = {
      id,
      type,
      name: file.name,
      contentType: file.type,
      file,
      status: { type: "running", reason: "uploading", progress: 0 },
    };

    if (!ACCEPTED_TYPES.has(file.type)) {
      yield {
        ...base,
        status: {
          type: "incomplete",
          reason: "error",
          message: "Choose a PDF, JPEG, PNG, or WebP file.",
        },
      };
      return;
    }
    if (file.size > MAX_FILE_SIZE) {
      yield {
        ...base,
        status: {
          type: "incomplete",
          reason: "error",
          message: "Attachments must be 4 MiB or smaller.",
        },
      };
      return;
    }

    yield base;
    try {
      for await (const progress of uploadFile(file, id)) {
        yield { ...base, status: { type: "running", reason: "uploading", progress } };
      }
      yield {
        ...base,
        status: { type: "requires-action", reason: "composer-send" },
      };
    } catch (error) {
      yield {
        ...base,
        status: {
          type: "incomplete",
          reason: "error",
          message: error instanceof Error && ["Upload failed. Check your connection.", "Upload was cancelled.", "Attachments must be 4 MiB or smaller.", "Could not upload this file. Choose a valid PDF, JPEG, PNG, or WebP file.", "Upload failed. Remove the file and try again."].includes(error.message) ? error.message : "Upload failed. Remove the file and try again.",
        },
      };
    }
  },

  async send(attachment): Promise<CompleteAttachment> {
    const uploaded = attachment as UploadAttachment;
    return {
      ...uploaded,
      status: { type: "complete" },
      content: [
        {
          type: "file",
          data: uploaded.sourceId ?? uploaded.id,
          mimeType: uploaded.contentType ?? "application/octet-stream",
          filename: uploaded.name,
          sourceType: "id",
        },
      ],
    };
  },

  async remove(attachment: Attachment) {
    activeUploads.get(attachment.id)?.abort();
    const response = await fetch(`/api/attachments/${encodeURIComponent(attachment.id)}`, {
      method: "DELETE",
    });
    if (!response.ok) throw new Error("Could not remove the uploaded attachment.");
  },
} satisfies AttachmentAdapter;

export async function uploadAttachment(file: File, signal?: AbortSignal): Promise<CompleteAttachment> {
  if (!ACCEPTED_TYPES.has(file.type)) throw new Error("Choose a PDF, JPEG, PNG, or WebP file.");
  if (file.size > MAX_FILE_SIZE) throw new Error("Attachments must be 4 MiB or smaller.");
  const id = crypto.randomUUID();
  try {
    for await (const _progress of uploadFile(file, id, signal)) { void _progress; }
    signal?.throwIfAborted();
    return await attachmentAdapter.send({
      id, type: file.type.startsWith("image/") ? "image" : "document", name: file.name,
      contentType: file.type, file, status: { type: "requires-action", reason: "composer-send" },
    });
  } catch (error) {
    if (signal?.aborted) {
      void fetch(`/api/attachments/${encodeURIComponent(id)}`, { method: "DELETE" }).catch(() => {});
    }
    throw error;
  }
}

export function safeImageSource(src: string | undefined): string | undefined {
  if (!src) return undefined;
  if (/^\/api\/attachments\/[a-zA-Z0-9-]+$/.test(src)) return src;
  if (/^data:image\/(png|jpeg|webp);base64,[a-zA-Z0-9+/=]+$/i.test(src)) return src;
  if (/^blob:/.test(src)) return src;
  if (/^https:\/\//i.test(src) && URL.canParse(src)) {
    const url = new URL(src);
    if (!url.username && !url.password) return url.href;
  }
  return undefined;
}
