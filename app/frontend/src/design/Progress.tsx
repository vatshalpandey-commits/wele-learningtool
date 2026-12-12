/** A 2 px progress line, always next to its number in text (AUDIT_AND_UI_BLUEPRINT 5.6.7). `value` is 0 to 1. */
import { cn } from "@/lib/utils";

export function Progress({ value, label, showValue = true, className }: {
  value: number; label: string; showValue?: boolean; className?: string;
}) {
  const pct = Math.round(Math.min(1, Math.max(0, value)) * 100);
  return (
    <div className={cn("flex items-center gap-3", className)}>
      <div role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct} className="h-0.5 w-full flex-1 bg-rule">
        <div className="h-full bg-accent" style={{ width: `${pct}%` }} />
      </div>
      {showValue ? <span className="t-small tabular shrink-0 text-ink">{pct}%</span> : null}
    </div>
  );
}
