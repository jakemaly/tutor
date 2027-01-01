import { useAuiState } from "@assistant-ui/react";
import { cn } from "@/lib/utils";

const dayFormat = new Intl.DateTimeFormat(undefined, {
  month: "short",
  day: "numeric",
  year: "numeric",
});
const timeFormat = new Intl.DateTimeFormat(undefined, {
  hour: "numeric",
  minute: "2-digit",
});

export function MessageDaySeparator() {
  const show = useAuiState((state) => {
    const previous = state.thread.messages[state.message.index - 1]?.createdAt ?? new Date();
    return state.message.createdAt.toDateString() !== previous.toDateString();
  });
  const createdAt = useAuiState((state) => state.message.createdAt);

  if (!show) return null;

  return (
    <div
      aria-hidden="true"
      className="aui-message-day-separator col-[1/-1] flex w-full items-center gap-2.5 py-1"
    >
      <span className="bg-foreground/[0.08] h-px flex-1" />
      <span className="text-xs text-muted-foreground">
        {dayFormat.format(createdAt)}
      </span>
      <span className="bg-foreground/[0.08] h-px flex-1" />
    </div>
  );
}

export function MessageTimestamp({ align = "start" }: { align?: "start" | "end" }) {
  const createdAt = useAuiState((state) => state.message.createdAt);

  return (
    <div
      className={cn(
        "aui-message-timestamp text-xs text-muted-foreground absolute z-10 whitespace-nowrap tabular-nums opacity-0 transition-opacity duration-200 group-hover/message-root:opacity-100 group-focus-within/message-root:opacity-100 motion-reduce:transition-none",
        align === "end"
          ? "top-auto bottom-0 left-full ml-2"
          : "right-full bottom-7.5 mr-2",
      )}
    >
      {timeFormat.format(createdAt)}
    </div>
  );
}
