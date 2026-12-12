/**
 * A menu (AUDIT_AND_UI_BLUEPRINT 5.6.10) on Radix DropdownMenu: canvas fill, 1 px ink border, 10 px radius, 40 px
 * items. A destructive item is in the danger colour. A radio item shows `Check` at its right when chosen.
 */
import * as MenuPrimitive from "@radix-ui/react-dropdown-menu";
import { Check } from "lucide-react";
import * as React from "react";
import { cn } from "@/lib/utils";

export const Menu = MenuPrimitive.Root;
export const MenuTrigger = MenuPrimitive.Trigger;
export const MenuRadioGroup = MenuPrimitive.RadioGroup;

export function MenuContent({ className, align = "end", ...props }: React.ComponentPropsWithoutRef<typeof MenuPrimitive.Content>) {
  return (
    <MenuPrimitive.Portal>
      <MenuPrimitive.Content
        align={align}
        sideOffset={8}
        className={cn("z-50 min-w-[200px] rounded-md border border-ink bg-canvas p-2", className)}
        {...props}
      />
    </MenuPrimitive.Portal>
  );
}

const ITEM = "t-small flex h-10 cursor-default items-center gap-3 rounded-sm px-3 text-ink outline-none select-none data-[disabled]:pointer-events-none data-[disabled]:opacity-40 data-[highlighted]:bg-surface";

export function MenuItem({ className, destructive, ...props }: React.ComponentPropsWithoutRef<typeof MenuPrimitive.Item> & { destructive?: boolean }) {
  return <MenuPrimitive.Item className={cn(ITEM, destructive && "text-danger", className)} {...props} />;
}

export function MenuRadioItem({ className, children, ...props }: React.ComponentPropsWithoutRef<typeof MenuPrimitive.RadioItem>) {
  return (
    <MenuPrimitive.RadioItem className={cn(ITEM, "justify-between", className)} {...props}>
      <span>{children}</span>
      <MenuPrimitive.ItemIndicator><Check className="size-5" strokeWidth={1.5} aria-hidden /></MenuPrimitive.ItemIndicator>
    </MenuPrimitive.RadioItem>
  );
}
