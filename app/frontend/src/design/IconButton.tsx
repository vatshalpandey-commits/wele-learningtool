/**
 * The circular trigger (AUDIT_AND_UI_BLUEPRINT 5.6.2). The icon is named, not passed, so only the icons of 5.5 can be
 * used, and the accessible name is required.
 */
import {
  ArrowRight, ArrowUp, Captions, Check, ChevronsLeft, ChevronsRight, Maximize, Mic, Minus, Pause, Play, Plus, Square, Volume2, VolumeX, X,
  type LucideIcon,
} from "lucide-react";
import * as React from "react";
import { cn } from "@/lib/utils";

export const ICONS = {
  // circular triggers
  plus: Plus, minus: Minus, "arrow-right": ArrowRight, x: X, check: Check,
  // video transport
  play: Play, pause: Pause, volume: Volume2, muted: VolumeX, captions: Captions, fullscreen: Maximize,
  // composer
  mic: Mic, stop: Square, send: ArrowUp,
  // the questions side panel of the lecture (ADR-0031): bring it in, put it away
  "panel-open": ChevronsLeft, "panel-close": ChevronsRight,
} satisfies Record<string, LucideIcon>;

export type IconName = keyof typeof ICONS;

export interface IconButtonProps extends Omit<React.ButtonHTMLAttributes<HTMLButtonElement>, "aria-label" | "children"> {
  icon: IconName;
  /** The accessible name. Required: the button shows no text. */
  label: string;
  size?: "md" | "sm";
  /** Filled with the CTA colour at rest (the send button when there is text; the recording stop button uses `danger`). */
  tone?: "default" | "filled" | "danger";
}

/**
 * The circle of an `IconButton` as decoration, for a whole-row link that ends in the trigger (a link may not hold a
 * button). It fills when the row (`group`) is hovered.
 */
export function IconCircle({ icon, className }: { icon: IconName; className?: string }) {
  const Icon = ICONS[icon];
  return (
    <span
      aria-hidden
      className={cn(
        "inline-flex size-10 shrink-0 items-center justify-center rounded-full border border-cta text-ink group-hover:bg-cta group-hover:text-on-cta",
        className,
      )}
    >
      <Icon className="size-5" strokeWidth={1.5} />
    </span>
  );
}

export const IconButton = React.forwardRef<HTMLButtonElement, IconButtonProps>(
  ({ icon, label, size = "md", tone = "default", className, type, ...props }, ref) => {
    const Icon = ICONS[icon];
    return (
      <button
        ref={ref}
        type={type ?? "button"}
        aria-label={label}
        className={cn(
          "inline-flex shrink-0 items-center justify-center rounded-full border border-cta bg-transparent text-ink",
          "hover:bg-cta hover:text-on-cta active:bg-cta active:text-on-cta",
          "aria-expanded:bg-cta aria-expanded:text-on-cta aria-pressed:bg-cta aria-pressed:text-on-cta",
          "disabled:pointer-events-none disabled:opacity-40 pointer-coarse:size-11",
          size === "md" ? "size-10" : "size-9",
          tone === "filled" && "bg-cta text-on-cta",
          tone === "danger" && "border-danger bg-danger text-on-cta hover:bg-danger",
          className,
        )}
        {...props}
      >
        <Icon className="size-5" strokeWidth={1.5} aria-hidden />
      </button>
    );
  },
);
IconButton.displayName = "IconButton";
