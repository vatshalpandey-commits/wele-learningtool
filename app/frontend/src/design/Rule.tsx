/** A horizontal rule: `strong` (1.5 px ink) starts a section; the default (1 px) separates rows. Decoration only. */
import { cn } from "@/lib/utils";

export function Rule({ strong, className }: { strong?: boolean; className?: string }) {
  return (
    <hr
      aria-hidden
      className={cn("m-0 border-0", strong ? "border-t-[1.5px] border-rule-strong" : "border-t border-rule", className)}
      data-strong={strong || undefined}
    />
  );
}
