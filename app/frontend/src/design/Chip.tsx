/**
 * A text choice or suggestion (AUDIT_AND_UI_BLUEPRINT 5.6.7): starter questions, follow-ups, citation chips.
 * `active` sets `aria-pressed`; leave it undefined for a chip that is not a toggle.
 */
import * as React from "react";
import { cn } from "@/lib/utils";

export interface ChipProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  active?: boolean;
  /** Citation chips: 28 px tall, 13 px tabular text, room for a 28 × 16 slide thumbnail. */
  size?: "md" | "citation";
}

export const Chip = React.forwardRef<HTMLButtonElement, ChipProps>(({ active, size = "md", className, type, ...props }, ref) => (
  <button
    ref={ref}
    type={type ?? "button"}
    aria-pressed={active}
    className={cn(
      "inline-flex shrink-0 items-center gap-2 rounded-full border border-control text-ink hover:border-ink disabled:pointer-events-none disabled:opacity-40",
      "aria-pressed:border-cta aria-pressed:bg-cta aria-pressed:text-on-cta",
      size === "md" ? "t-small h-9 px-4 text-ink" : "tabular h-7 px-3 text-[0.8125rem]",
      className,
    )}
    {...props}
  />
));
Chip.displayName = "Chip";
