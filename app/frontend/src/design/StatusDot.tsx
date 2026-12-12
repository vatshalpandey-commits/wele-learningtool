/**
 * An 8 px circle and its words (AUDIT_AND_UI_BLUEPRINT 5.6.3). Colour never carries the meaning alone: the label is
 * required. A working status is followed by its percentage, never a spinner.
 */
import type * as React from "react";
import { cn } from "@/lib/utils";

export type StatusTone = "done" | "current" | "working" | "waiting" | "attention" | "failed";

const CIRCLE: Record<StatusTone, string> = {
  done: "bg-accent",
  current: "border-[1.5px] border-accent",
  working: "border-[1.5px] border-ink",
  waiting: "border-[1.5px] border-control",
  attention: "bg-warning",
  failed: "bg-danger",
};

export function StatusDot({ tone, children, className }: { tone: StatusTone; children: React.ReactNode; className?: string }) {
  return (
    <span className={cn("t-small inline-flex items-center gap-2 text-ink", className)} data-tone={tone}>
      <span className={cn("size-2 shrink-0 rounded-full", CIRCLE[tone])} aria-hidden />
      {children}
    </span>
  );
}
