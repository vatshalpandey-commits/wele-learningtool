/** A 44 × 24 switch (AUDIT_AND_UI_BLUEPRINT 5.6.7). On is the CTA colour, never green. */
import * as SwitchPrimitive from "@radix-ui/react-switch";
import * as React from "react";
import { cn } from "@/lib/utils";

export const Switch = React.forwardRef<
  React.ComponentRef<typeof SwitchPrimitive.Root>,
  React.ComponentPropsWithoutRef<typeof SwitchPrimitive.Root>
>(({ className, ...props }, ref) => (
  <SwitchPrimitive.Root
    ref={ref}
    className={cn(
      "inline-flex h-6 w-11 shrink-0 items-center rounded-full border border-control bg-transparent",
      "data-[state=checked]:border-cta data-[state=checked]:bg-cta disabled:pointer-events-none disabled:opacity-40",
      className,
    )}
    {...props}
  >
    <SwitchPrimitive.Thumb className="block size-4 translate-x-[3px] rounded-full bg-control transition-transform data-[state=checked]:translate-x-[23px] data-[state=checked]:bg-on-cta" />
  </SwitchPrimitive.Root>
));
Switch.displayName = "Switch";
