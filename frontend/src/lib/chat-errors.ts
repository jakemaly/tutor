// Shared helpers that turn chat failures into learner-friendly messages.

// Details the backend sends with a rejected request (413, 422, 429, 503). Never message text.
export type ServerRejection = { status: number; detail?: string; code?: string; requestId?: string };

const NETWORK_ERROR = /failed to fetch|networkerror|network error|load failed|terminated|aborted/i;

// Turn any failure into a learner-friendly sentence that ends with a next step.
export function friendlyError(raw: unknown, rejection?: ServerRejection | null): string {
  const text =
    raw instanceof Error
      ? raw.message
      : typeof raw === "string"
        ? raw
        : typeof (raw as { message?: unknown } | null)?.message === "string"
          ? (raw as { message: string }).message
          : "";

  // Rejections from our backend already carry a clear message; add the reference for support.
  let detail = rejection?.detail;
  let requestId = rejection?.requestId;
  let status = rejection?.status;
  if (!detail) {
    // The runtime may embed the JSON body in the error text, e.g. 'Status 429: {"detail": ...}'.
    const jsonStart = text.indexOf("{");
    if (jsonStart >= 0) {
      try {
        const body = JSON.parse(text.slice(jsonStart));
        if (typeof body.detail === "string") detail = body.detail;
        if (typeof body.request_id === "string") requestId = body.request_id;
      } catch {
        // Not JSON; fall through to the generic messages below.
      }
    }
    const statusMatch = text.match(/\b(4\d\d|5\d\d)\b/);
    if (!status && statusMatch) status = Number(statusMatch[1]);
  }
  if (detail) {
    return requestId && !detail.includes(requestId) ? `${detail} (Reference: ${requestId})` : detail;
  }

  // Messages streamed by the backend are already friendly and include a reference.
  if (text.includes("(Reference:")) return text;

  if (status === 429) return "Too many answers are being generated right now. Wait a few seconds and try again.";
  if (status === 413) return "Your message is too long. Shorten it or start a new chat, then try again.";
  if (status === 422) return "That message could not be sent. Check that it contains text and try again.";
  if (status && status >= 500) {
    return "The tutor server is not available right now. Make sure the backend is running, then press Retry.";
  }
  if (NETWORK_ERROR.test(text) || (raw instanceof TypeError && !status)) {
    return "The connection to the tutor server was lost. Check that the app is still running and your internet connection, then press Retry.";
  }
  return "Something went wrong while getting an answer. Press Retry, or start a new chat if it keeps happening.";
}

// Seconds without new streamed text before a running answer counts as a dropped connection.
// Longer than the backend's own 30-second stall timeout, so a live backend reports stalls first.
export const STALL_SECONDS = 45;

export const STALLED_MESSAGE =
  "The connection to the tutor server was lost before the answer finished. Check that the app is still running, then press Retry.";

// Assistant messages ended by the stall watchdog, so they say "connection lost", not "you stopped".
export const stalledMessageIds = new Set<string>();