import { Suspense, lazy, type ComponentType } from "react";
import { ErrorBoundary } from "@/components/error-state";

export function createDeferredMarkdown(load: () => Promise<{ default: ComponentType }>) {
  const Markdown = lazy(load);
  return function DeferredMarkdown({ text }: { text: string }) {
    const fallback = <div className="whitespace-pre-wrap">{text}</div>;
    return <ErrorBoundary fallback={fallback}>
      <Suspense fallback={fallback}><Markdown /></Suspense>
    </ErrorBoundary>;
  };
}
