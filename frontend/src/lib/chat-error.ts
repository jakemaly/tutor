export interface ChatErrorDisplay {
  title: string;
  detail: string;
}

interface LimitBody {
  reason?: string;
  limit?: number;
  reset_at?: string;
}

const FALLBACK: ChatErrorDisplay = { title: "Something went wrong", detail: "The response could not be completed. Please try again." };
const TOO_SLOW: ChatErrorDisplay = { title: "The reply took too long.", detail: "Retry, or ask a shorter question." };

function errorMessage(error: unknown): string | undefined {
  if (typeof error === "string") return error;
  if (error && typeof error === "object" && "message" in error) {
    const { message } = error as { message: unknown };
    if (typeof message === "string") return message;
  }
  return undefined;
}

/** Local, human time at which a daily limit resets (the server sends a UTC timestamp). */
export function formatReset(resetAt: string | number): string | undefined {
  const date = new Date(resetAt);
  if (Number.isNaN(date.getTime())) return undefined;
  return date.toLocaleString(undefined, {
    weekday: "short",
    hour: "numeric",
    minute: "2-digit",
  });
}

/** Turn a stream error or a rejected `/api/chat` response (`Status 429: {...}`) into popup text. */
export function describeChatError(error: unknown): ChatErrorDisplay {
  const message = errorMessage(error)?.trim() ?? "";
  if (message.startsWith("The reply took too long")) return TOO_SLOW;
  const response = /^Status (\d{3}):\s*([\s\S]*)$/.exec(message);
  if (!response) return FALLBACK;

  let body: LimitBody;
  try {
    body = JSON.parse(response[2]) ?? {};
  } catch {
    body = {};
  }

  if (body.reason === "daily_limit") {
    const reset = typeof body.reset_at === "string" ? formatReset(body.reset_at) : undefined;
    const used = typeof body.limit === "number" && Number.isFinite(body.limit) ? `You've used all ${body.limit} replies for today.` : "";
    const when = reset ? `Chat is available again ${reset}.` : "Chat is available again tomorrow.";
    return {
      title: "Daily reply limit reached.",
      detail: [used, when].filter(Boolean).join(" "),
    };
  }
  if (body.reason === "concurrent_limit") {
    return {
      title: "A reply is already running.",
      detail: "Wait for it to finish, then try again.",
    };
  }
  if (response[1] === "401") {
    // The runtime refreshes the guest session after a 401, so Retry starts the reply.
    return {
      title: "Your session needed refreshing.",
      detail: "Press Retry to continue.",
    };
  }
  if (response[1] === "504") return TOO_SLOW;
  if (response[1] === "413") return { title: "This message is too large.", detail: "Shorten it or remove an attachment, then send it again." };
  if (response[1] === "422" || response[1] === "400") return { title: "Could not send this message.", detail: "Check the message and attachments, then send it again." };
  return FALLBACK;
}
