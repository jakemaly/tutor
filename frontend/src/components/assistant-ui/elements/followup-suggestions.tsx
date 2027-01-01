import type { FC } from "react";
import { ThreadPrimitive, useAuiState, type ToolCallMessagePartProps } from "@assistant-ui/react";
import { useDailyLimitReached } from "@/lib/chat-limits";

// The backend sends up to three follow-up prompts as a UI-only `suggest_next_prompts` tool call.
export const FollowupSuggestions: FC<ToolCallMessagePartProps<{ prompts?: string[] }>> = ({
  args,
}) => {
  const isLast = useAuiState((s) => s.message.isLast);
  const isRunning = useAuiState((s) => s.thread.isRunning);
  // Tapping a follow-up sends it, so none are offered while the daily limit applies.
  const dailyLimited = useDailyLimitReached();
  const prompts = (args.prompts ?? []).filter((p) => typeof p === "string" && p.trim()).slice(0, 3);

  // Only the latest reply offers follow-ups, and only once it has finished.
  if (!isLast || isRunning || dailyLimited || prompts.length === 0) return null;

  return (
    <div className="aui-followup-suggestions" role="group" aria-label="Suggested follow-ups">
      {prompts.map((prompt) => (
        <ThreadPrimitive.Suggestion key={prompt} prompt={prompt} send className="max-w-full text-left [overflow-wrap:anywhere]">
          {prompt}
        </ThreadPrimitive.Suggestion>
      ))}
    </div>
  );
};
