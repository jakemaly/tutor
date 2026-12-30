"use client";

import type { ComponentProps, CSSProperties } from "react";
import { cn } from "@/lib/utils";
import { metadata, ShimmerLabel } from "@/components/surfaces";

export function ThinkingIndicator({
  label,
  elapsed,
  icon = "thinking",
  className,
  ...props
}: Omit<ComponentProps<"div">, "children" | "label" | "elapsed"> & {
  label: string;
  elapsed?: string;
  icon?: "thinking" | "modal";
}) {
  return (
    <div
      data-slot="thinking-indicator"
      className={cn(
        "text-muted-foreground flex items-center gap-2.5 text-sm",
        className,
      )}

      {...props}
    >
      {icon === "modal" ? (
        <img src="https://modal-cdn.com/modal-logo-icon.png" alt="Modal" className="size-4 shrink-0 object-contain" />
      ) : (
        <span
          aria-hidden
          className="size-1.5 shrink-0 animate-pulse rounded-full bg-[var(--color-brand-teal)] motion-reduce:animate-none"
        />
      )}
      <ShimmerLabel
        key={label}
        style={{
          "--shimmer-color": "color-mix(in srgb, currentColor 25%, white)",
          "--shimmer-duration": 1650,
          "--shimmer-repeat-delay": 1350,
        } as CSSProperties}
        className="fade-in slide-in-from-bottom-1 animate-in relative inline-block min-w-0 truncate leading-tight duration-300"
      >
        {label}
      </ShimmerLabel>
      {elapsed !== undefined && (
        <span
          className={cn(metadata, "text-muted-foreground shrink-0 tabular-nums")}
        >
          {elapsed}
        </span>
      )}
    </div>
  );
}
