/** Button (AUDIT_AND_UI_BLUEPRINT 5.6.1): text only, except the busy spinner before the label. */
import { Slot } from "@radix-ui/react-slot";
import { Loader2 } from "lucide-react";
import * as React from "react";
import { cn } from "@/lib/utils";

export type ButtonVariant = "primary" | "secondary" | "text" | "danger";
export type ButtonSize = "md" | "sm";

const VARIANT: Record<ButtonVariant, string> = {
  primary: "rounded-md bg-cta text-on-cta hover:bg-cta-hover active:bg-cta-hover",
  secondary: "rounded-md border border-cta bg-transparent text-ink hover:bg-cta hover:text-on-cta active:bg-cta active:text-on-cta",
  text: "text-ink underline decoration-1 underline-offset-4 hover:text-accent-text active:text-accent-text",
  // The danger fill keeps the locked light value; its text is `on-cta`, white in light and near-black in dark, where
  // the danger red is light.
  danger:
    "rounded-md bg-danger text-on-cta hover:bg-[color-mix(in_srgb,var(--danger)_90%,black)] active:bg-[color-mix(in_srgb,var(--danger)_90%,black)]",
};

const SIZE: Record<ButtonSize, string> = { md: "h-12 px-6 text-base", sm: "h-9 px-4 text-sm" };
const TEXT_SIZE: Record<ButtonSize, string> = { md: "text-base", sm: "text-sm" };

/** The classes of a button, for an element that is not a `<button>` (the skip link). */
export function buttonClass(variant: ButtonVariant = "primary", size: ButtonSize = "md", className?: string): string {
  return cn(
    "inline-flex shrink-0 items-center justify-center gap-2 font-medium whitespace-nowrap disabled:pointer-events-none disabled:opacity-40 aria-disabled:pointer-events-none aria-disabled:opacity-40",
    VARIANT[variant],
    variant === "text" ? TEXT_SIZE[size] : SIZE[size],
    className,
  );
}

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  /** Shows the spinner before the label and disables the button. */
  busy?: boolean;
  asChild?: boolean;
}

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ variant = "primary", size = "md", busy, asChild, className, type, disabled, children, ...props }, ref) => {
    const Comp = asChild ? Slot : "button";
    return (
      <Comp
        ref={ref}
        type={asChild ? undefined : (type ?? "button")}
        disabled={asChild ? undefined : disabled || busy}
        aria-busy={busy || undefined}
        className={buttonClass(variant, size, className)}
        {...props}
      >
        {asChild ? children : (
          <>
            {busy ? <Loader2 className="size-4 animate-spin" strokeWidth={1.5} aria-hidden data-testid="busy" /> : null}
            {children}
          </>
        )}
      </Comp>
    );
  },
);
Button.displayName = "Button";
