"use client";

import { GlobeIcon } from "lucide-react";
import type { ComponentProps } from "react";
import { cn } from "@/lib/utils";

export function WebCitationChip({
  href,
  className,
  children,
  ...props
}: ComponentProps<"a">) {
  return (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className={cn(
        "bg-muted text-muted-foreground hover:bg-muted/70 hover:text-foreground mx-0.5 inline-flex max-w-56 items-center gap-1 rounded-full border px-2 py-0.5 align-middle text-xs no-underline transition-colors",
        className,
      )}
      {...props}
    >
      <GlobeIcon className="size-3 shrink-0" aria-hidden="true" />
      <span className="truncate">{children}</span>
    </a>
  );
}