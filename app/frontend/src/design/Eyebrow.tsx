/** The small uppercase label above a heading (AUDIT_AND_UI_BLUEPRINT 5.6.3). `dot={false}` for column heads. */
import type * as React from "react";
import { cn } from "@/lib/utils";

export function Eyebrow({ children, dot = true, className }: { children: React.ReactNode; dot?: boolean; className?: string }) {
  return (
    <p className={cn("t-eyebrow flex items-center gap-2", className)}>
      {dot ? <span className="size-2 shrink-0 rounded-full bg-accent" aria-hidden data-testid="eyebrow-dot" /> : null}
      {children}
    </p>
  );
}
