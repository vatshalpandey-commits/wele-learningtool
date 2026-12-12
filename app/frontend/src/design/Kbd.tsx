/** A key name, as in the shortcut list (AUDIT_AND_UI_BLUEPRINT 5.6.7). */
import type * as React from "react";

export function Kbd({ children }: { children: React.ReactNode }) {
  return <kbd className="t-mono rounded-sm border border-control px-1.5 py-0.5 text-ink">{children}</kbd>;
}
