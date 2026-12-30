import { Component, Suspense, lazy, type ComponentType, type ReactNode } from "react";

type TextProps = { text: string };

class MarkdownErrorBoundary extends Component<{ fallback: ReactNode; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    return this.state.failed ? this.props.fallback : this.props.children;
  }
}

export function createDeferredMarkdown(load: () => Promise<{ default: ComponentType }>) {
  const Markdown = lazy(load);
  return function DeferredMarkdown({ text }: TextProps) {
    const fallback = <div className="whitespace-pre-wrap">{text}</div>;
    return <MarkdownErrorBoundary fallback={fallback}>
      <Suspense fallback={fallback}><Markdown /></Suspense>
    </MarkdownErrorBoundary>;
  };
}
