/** A slider with a 2 px track, an ink range and a 14 px thumb, in a 24 px hit area (AUDIT_AND_UI_BLUEPRINT 5.6.7). */
import * as SliderPrimitive from "@radix-ui/react-slider";
import * as React from "react";
import { cn } from "@/lib/utils";

export const Slider = React.forwardRef<
  React.ComponentRef<typeof SliderPrimitive.Root>,
  React.ComponentPropsWithoutRef<typeof SliderPrimitive.Root> & { label: string }
>(({ className, label, ...props }, ref) => (
  <SliderPrimitive.Root ref={ref} className={cn("relative flex h-6 w-full touch-none items-center select-none", className)} {...props}>
    <SliderPrimitive.Track className="relative h-0.5 w-full grow bg-rule">
      <SliderPrimitive.Range className="absolute h-full bg-ink" />
    </SliderPrimitive.Track>
    <SliderPrimitive.Thumb aria-label={label} className="block size-3.5 rounded-full bg-ink disabled:opacity-40" />
  </SliderPrimitive.Root>
));
Slider.displayName = "Slider";
