/**
 * The top of a screen (AUDIT_AND_UI_BLUEPRINT 5.6.8): eyebrow, 24 px, the one `h1` (its key phrase in `<em>`), 24 px,
 * one sentence, 32 px, one primary action and one text action. `display` for Home, Signed out and Set up.
 */
import type * as React from "react";
import { Eyebrow } from "@/design/Eyebrow";
import { cn } from "@/lib/utils";

export function PageIntro({ eyebrow, title, lead, action, secondary, display = false, className }: {
  eyebrow?: React.ReactNode; title: React.ReactNode; lead?: React.ReactNode; action?: React.ReactNode;
  secondary?: React.ReactNode; display?: boolean; className?: string;
}) {
  return (
    <header className={cn("flex flex-col", className)} data-testid="page-header">
      {eyebrow ? <div className="mb-6"><Eyebrow>{eyebrow}</Eyebrow></div> : null}
      <h1 className={display ? "t-display" : "t-page"}>{title}</h1>
      {lead ? <p className="t-body mt-6 max-w-[44ch]">{lead}</p> : null}
      {action || secondary ? <div className="mt-8 flex flex-wrap items-center gap-6">{action}{secondary}</div> : null}
    </header>
  );
}
