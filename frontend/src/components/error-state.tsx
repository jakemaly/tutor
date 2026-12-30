import type { ComponentProps } from "react";
import { CircleAlertIcon, RefreshCwIcon } from "lucide-react";
import { cn } from "@/lib/utils";

export interface ErrorStateProps extends Omit<ComponentProps<"div">, "children" | "role"> {
  title: string;
  detail: string;
  retrying?: boolean;
  retryDisabled?: boolean;
  actionLabel?: string;
  onRetry?: () => void;
}

export function ErrorState({ title, detail, retrying = false, retryDisabled = false, actionLabel = "Retry", onRetry, className, ...props }: ErrorStateProps) {
  if (retrying) return <div className={cn("error-state", className)} role="status" {...props}>Retrying…</div>;
  return (
    <div data-slot="error-state" role="alert" className={cn("error-state", className)} {...props}>
      <CircleAlertIcon className="error-state-icon" aria-hidden="true" />
      <div className="error-state-copy">
        <p className="error-state-title">{title}</p>
        {detail && <p>{detail}</p>}
      </div>
      {onRetry && <button type="button" className="error-state-action" onClick={onRetry} disabled={retryDisabled}>
        {actionLabel === "Retry" && <RefreshCwIcon aria-hidden="true" />}{actionLabel}
      </button>}
    </div>
  );
}
