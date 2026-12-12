/**
 * A line inside a page that needs attention (AUDIT_AND_UI_BLUEPRINT 5.6.8): a 2 px left rule in the tone's colour, no
 * fill, an optional text button at the end. Danger is an alert; the other tones are a status.
 */
import type * as React from "react";
import { cn } from "@/lib/utils";

export type NoticeTone = "warning" | "danger" | "ink";

const RULE: Record<NoticeTone, string> = { warning: "border-warning", danger: "border-danger", ink: "border-ink" };

export function Notice({ tone = "ink", children, action, className }: {
  tone?: NoticeTone; children: React.ReactNode; action?: React.ReactNode; className?: string;
}) {
  return (
    <div
      role={tone === "danger" ? "alert" : "status"}
      data-tone={tone}
      className={cn("t-small flex flex-wrap items-baseline gap-x-4 gap-y-2 border-s-2 py-1 ps-4 text-ink", RULE[tone], className)}
    >
      <div className="min-w-0 flex-1">{children}</div>
      {action}
    </div>
  );
}
