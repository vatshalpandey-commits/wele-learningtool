/**
 * The two splits of AUDIT_AND_UI_BLUEPRINT 5.4, from 1024 px on a 12-column grid with a 32 px gap.
 * A: context left (5 columns, sticky), work right (7). B: work left (7), context right (5, sticky, full height).
 * Below 1024 px: context, 48 px, then the work.
 */
import type * as React from "react";
import { cn } from "@/lib/utils";

export function SplitLayout({ context, children, variant = "A", className }: {
  context: React.ReactNode; children: React.ReactNode; variant?: "A" | "B"; className?: string;
}) {
  if (variant === "A") {
    return (
      <div className={cn("flex flex-col gap-12 lg:grid lg:grid-cols-12 lg:items-start lg:gap-8", className)}>
        <div className="lg:sticky lg:top-[calc(var(--bar-h)+48px)] lg:col-span-5" data-column="context">{context}</div>
        <div className="min-w-0 lg:col-span-7" data-column="work">{children}</div>
      </div>
    );
  }
  return (
    <div className={cn("flex flex-col gap-12 lg:grid lg:grid-cols-12 lg:items-start lg:gap-8", className)}>
      <div className="min-w-0 lg:order-2 lg:sticky lg:top-(--bar-h) lg:col-span-5 lg:h-[calc(100dvh-var(--bar-h))]" data-column="context">{context}</div>
      <div className="min-w-0 lg:order-1 lg:col-span-7" data-column="work">{children}</div>
    </div>
  );
}
