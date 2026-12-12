/** A heading, one sentence, one button; left-aligned, no art (AUDIT_AND_UI_BLUEPRINT 5.6.8). */
import type * as React from "react";
import { cn } from "@/lib/utils";

export function EmptyState({ title, text, action, level = 2, className }: {
  title: string; text?: React.ReactNode; action?: React.ReactNode; level?: 1 | 2 | 3; className?: string;
}) {
  const Heading = `h${level}` as "h1" | "h2" | "h3";
  return (
    <section className={cn("border-t-[1.5px] border-rule-strong py-8", className)} data-testid="empty-state">
      <Heading className="t-title">{title}</Heading>
      {text ? <p className="t-body mt-3">{text}</p> : null}
      {action ? <div className="mt-6">{action}</div> : null}
    </section>
  );
}
