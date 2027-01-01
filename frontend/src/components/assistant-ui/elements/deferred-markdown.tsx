import { Suspense, lazy, useState, type ComponentType } from "react";
import { ErrorBoundary } from "@/components/error-state";

export function createDeferredMarkdown(load: () => Promise<{ default: ComponentType }>) {
  const create = () => lazy(() => load().catch((error: unknown) => {
    // React caches a failed load, so messages shown later need a new component to try again.
    latest = create();
    throw error;
  }));
  let latest = create();
  return function DeferredMarkdown({ text }: { text: string }) {
    const [Markdown] = useState(() => latest);
    const fallback = <div className="whitespace-pre-wrap">{text}</div>;
    return <ErrorBoundary fallback={fallback}>
      <Suspense fallback={fallback}><Markdown /></Suspense>
    </ErrorBoundary>;
  };
}
