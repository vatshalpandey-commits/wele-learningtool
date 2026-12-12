/** "Details" for support: the technical code and message, closed by default. */
import type * as React from "react";
import { tx } from "@/i18n";

export function Details({ code, children }: { code?: string | null; children?: React.ReactNode }) {
  if (!code && !children) return null;
  return (
    <details className="t-small">
      <summary className="cursor-pointer select-none underline decoration-1 underline-offset-4 hover:text-ink">{tx("Details")}</summary>
      <div className="mt-2 flex flex-col gap-1">
        {code ? <code className="t-mono text-ink">{code}</code> : null}
        {children}
      </div>
    </details>
  );
}
