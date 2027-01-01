import type { SyntaxHighlighterProps } from "@assistant-ui/react-markdown";
import { useAuiState } from "@assistant-ui/react";
import { useShikiHighlighter } from "react-shiki";

export const SyntaxHighlighter = ({ code, language }: SyntaxHighlighterProps) => {
  const isStreaming = useAuiState((state) => state.part.status.type === "running");
  const trimmed = code.trim();
  if (isStreaming) {
    return (
      <div className="aui-shiki-base aui-shiki-streaming">
        <pre>
          <code>{trimmed}</code>
        </pre>
      </div>
    );
  }

  return <SettledCode code={trimmed} language={language || "text"} />;
};

import { useEffect, useState } from "react";

const SettledCode = ({ code, language }: { code: string; language: string }) => {
  const [dark, setDark] = useState(false);
  useEffect(() => {
    const query = window.matchMedia("(prefers-color-scheme: dark)");
    setDark(query.matches);
    const onChange = (event: MediaQueryListEvent) => setDark(event.matches);
    query.addEventListener("change", onChange);
    return () => query.removeEventListener("change", onChange);
  }, []);
  const highlighted = useShikiHighlighter(
    code,
    language,
    dark ? "github-dark-default" : "github-light-default",
    { delay: 150 },
  );

  return (
    <div className="aui-shiki-base">
      {highlighted ?? (
        <pre>
          <code>{code}</code>
        </pre>
      )}
    </div>
  );
};
