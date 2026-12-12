/**
 * A tooltip that opens on hover and on keyboard focus (AUDIT_AND_UI_BLUEPRINT 5.6.10): CTA fill, no arrow. The
 * `preview` variant (a transcript moment) is canvas with a 1 px ink border. There is one `TooltipProvider` for the whole
 * app (fix M15), so moving between neighbouring chips skips the delay.
 */
import * as TooltipPrimitive from "@radix-ui/react-tooltip";
import type * as React from "react";
import { cn } from "@/lib/utils";

export function TooltipProvider({ children }: { children: React.ReactNode }) {
  return <TooltipPrimitive.Provider delayDuration={250}>{children}</TooltipPrimitive.Provider>;
}

export function Tooltip({ content, children, side = "top", variant = "label", open, defaultOpen }: {
  content: React.ReactNode; children: React.ReactElement; side?: "top" | "bottom" | "left" | "right";
  variant?: "label" | "preview"; open?: boolean; defaultOpen?: boolean;
}) {
  return (
    <TooltipPrimitive.Root open={open} defaultOpen={defaultOpen}>
      <TooltipPrimitive.Trigger asChild>{children}</TooltipPrimitive.Trigger>
      <TooltipPrimitive.Portal>
        <TooltipPrimitive.Content
          side={side}
          sideOffset={8}
          data-variant={variant}
          className={cn(
            "t-small z-50 max-w-80 rounded-sm px-2.5 py-1.5",
            variant === "label" ? "bg-cta text-on-cta" : "border border-ink bg-canvas text-ink",
          )}
        >
          {content}
        </TooltipPrimitive.Content>
      </TooltipPrimitive.Portal>
    </TooltipPrimitive.Root>
  );
}
