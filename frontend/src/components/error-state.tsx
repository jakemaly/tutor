import { Component, type ReactNode } from "react";
import { CircleAlertIcon, RefreshCwIcon } from "lucide-react";
import { cn } from "@/lib/utils";

export function ErrorState({ title, detail, retrying, retryDisabled, actionLabel = "Retry", onRetry, className }: {
  title: string;
  detail: string;
  retrying?: boolean;
  retryDisabled?: boolean;
  actionLabel?: string;
  onRetry?: () => void;
  className?: string;
}) {
  if (retrying) return <div className={cn("error-state", className)} role="status">Retrying…</div>;
  return (
    <div role="alert" className={cn("error-state", className)}>
      <CircleAlertIcon className="error-state-icon" aria-hidden="true" />
      <div className="error-state-copy">
        <p className="error-state-title">{title}</p>
        <p>{detail}</p>
      </div>
      {onRetry && <button type="button" className="error-state-action" onClick={onRetry} disabled={retryDisabled}>
        {actionLabel === "Retry" && <RefreshCwIcon aria-hidden="true" />}{actionLabel}
      </button>}
    </div>
  );
}

export class ErrorBoundary extends Component<{ fallback: ReactNode; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() { return this.state.failed ? this.props.fallback : this.props.children; }
}
