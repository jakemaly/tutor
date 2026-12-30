"use client";

import type { ComponentProps } from "react";
import { SearchIcon } from "lucide-react";
import { cn } from "@/lib/utils";
import { field, ShimmerLabel } from "@/components/surfaces";

export interface WebSearchResult {
  title: string;
  domain: string;
  url: string;
}

export function WebSearch({
  query,
  results,
  searching,
  className,
  ...props
}: Omit<
  ComponentProps<"div">,
  "children" | "query" | "results" | "searching"
> & {
  query: string;
  results: readonly WebSearchResult[];
  searching: boolean;
}) {
  return (
    <div
      data-slot="web-search"
      className={cn("flex w-full min-w-0 max-w-sm flex-col gap-2.5", className)}

      {...props}
    >
      <span
        className={cn(
          field,
          "text-foreground/70 inline-flex w-fit max-w-full items-start gap-1.5 rounded-2xl px-3.5 py-2 text-xs",
        )}
      >
        <SearchIcon className="text-muted-foreground mt-0.5 size-3 shrink-0" aria-hidden="true" />
        <span className="min-w-0 [overflow-wrap:anywhere]">{query}</span>
      </span>
      <div className="text-muted-foreground text-xs">
        {searching ? (
          <ShimmerLabel className="relative inline-block leading-none">
            Searching
          </ShimmerLabel>
        ) : (
          <span className="fade-in animate-in duration-300">
            {results.length === 0
              ? "No sources found"
              : `Found ${results.length} ${results.length === 1 ? "source" : "sources"}`}
          </span>
        )}
      </div>
      <div className="flex min-h-[5.75rem] flex-col">
        {results.map((result) => (
          <a
            href={result.url}
            target="_blank"
            rel="noopener noreferrer"
            key={result.url}
            className="fade-in slide-in-from-bottom-1 animate-in fill-mode-both hover:bg-foreground/[0.03] flex min-w-0 items-start gap-2.5 rounded-xl px-2.5 py-1.5 transition-colors duration-300 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring"
          >
            <span aria-hidden="true" className="bg-foreground/[0.06] text-muted-foreground mt-0.5 flex size-4 shrink-0 items-center justify-center rounded text-xs font-medium">
              {result.domain.charAt(0).toUpperCase()}
            </span>
            <span className="flex min-w-0 flex-1 flex-col">
              <span className="text-foreground/90 text-sm [overflow-wrap:anywhere]">{result.title}</span>
              <span className="text-muted-foreground text-xs [overflow-wrap:anywhere]">{result.domain}</span>
            </span>
          </a>
        ))}
      </div>
    </div>
  );
}
