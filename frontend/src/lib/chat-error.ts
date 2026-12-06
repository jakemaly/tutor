const FALLBACK_TITLE = "Something went wrong";
const FALLBACK_DETAIL = "The response could not be completed. Please try again.";

export interface ChatErrorDisplay {
  title: string;
  detail: string;
}

interface LimitBody {
  reason?: string;
  detail?: string;
  limit?: number;
  reset_at?: string;
}

function errorMessage(error: unknown): string | undefined {
  if (typeof error === "string") return error;
  if (error && typeof error === "object" && "message" in error) {
    const { message } = error as { message: unknown };
    if (typeof message === "string") return message;
  }
  return undefined;
}

function formatReset(resetAt: string): string | undefined {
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
  const message = errorMessage(error)?.trim();
  if (!message) return { title: FALLBACK_TITLE, detail: FALLBACK_DETAIL };

  const response = /^Status (\d+): ([\s\S]*)$/.exec(message);
  if (!response) return { title: FALLBACK_TITLE, detail: message };

  let body: LimitBody;
  try {
    body = JSON.parse(response[2]) as LimitBody;
  } catch {
    return { title: FALLBACK_TITLE, detail: FALLBACK_DETAIL };
  }

  if (body.reason === "daily_limit") {
    const reset = body.reset_at ? formatReset(body.reset_at) : undefined;
    const used = body.limit ? `You've used all ${body.limit} replies for today.` : "";
    const when = reset ? `Chat is available again ${reset}.` : "Chat is available again tomorrow.";
    return {
      title: body.detail || "Daily reply limit reached.",
      detail: [used, when].filter(Boolean).join(" "),
    };
  }
  if (body.reason === "concurrent_limit") {
    return {
      title: body.detail || "A reply is already running.",
      detail: "Wait for it to finish, then try again.",
    };
  }
  return {
    title: FALLBACK_TITLE,
    detail: typeof body.detail === "string" && body.detail ? body.detail : FALLBACK_DETAIL,
  };
}
