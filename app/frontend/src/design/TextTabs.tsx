/**
 * Tabs as words on a hairline (AUDIT_AND_UI_BLUEPRINT 5.6.5), on Radix Tabs: the arrow keys move focus and the
 * selection together. A count is plain text after the label ("Notes 3").
 */
import * as TabsPrimitive from "@radix-ui/react-tabs";
import * as React from "react";
import { cn } from "@/lib/utils";

export const TextTabs = TabsPrimitive.Root;

export const TextTabsList = React.forwardRef<
  React.ComponentRef<typeof TabsPrimitive.List>,
  React.ComponentPropsWithoutRef<typeof TabsPrimitive.List>
>(({ className, ...props }, ref) => (
  <TabsPrimitive.List ref={ref} className={cn("flex gap-8 border-b border-rule", className)} {...props} />
));
TextTabsList.displayName = "TextTabsList";

export const TextTab = React.forwardRef<
  React.ComponentRef<typeof TabsPrimitive.Trigger>,
  React.ComponentPropsWithoutRef<typeof TabsPrimitive.Trigger> & { count?: number | string }
>(({ className, children, count, ...props }, ref) => (
  <TabsPrimitive.Trigger
    ref={ref}
    className={cn(
      "t-small relative py-3 font-medium whitespace-nowrap text-body hover:text-ink",
      "after:absolute after:inset-x-0 after:-bottom-px after:h-0.5 after:bg-ink after:opacity-0",
      "data-[state=active]:font-semibold data-[state=active]:text-ink data-[state=active]:after:opacity-100",
      className,
    )}
    {...props}
  >
    {children}
    {count !== undefined ? <span className="tabular font-normal text-body"> {count}</span> : null}
  </TabsPrimitive.Trigger>
));
TextTab.displayName = "TextTab";

export const TextTabsContent = React.forwardRef<
  React.ComponentRef<typeof TabsPrimitive.Content>,
  React.ComponentPropsWithoutRef<typeof TabsPrimitive.Content>
>(({ className, ...props }, ref) => <TabsPrimitive.Content ref={ref} className={cn("min-h-0 flex-1", className)} {...props} />);
TextTabsContent.displayName = "TextTabsContent";
