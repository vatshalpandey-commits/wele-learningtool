/**
 * A sheet (AUDIT_AND_UI_BLUEPRINT 5.6.10): the right edge, full height, up to 560 px wide, with a 1.5 px ink rule on its
 * left; under 640 px it comes from the bottom (90 % of the window at most). It enters with a 220 ms fade and an 8 px
 * slide; nothing else moves.
 */
import * as DialogPrimitive from "@radix-ui/react-dialog";
import type * as React from "react";
import { OverlayHeading, Scrim, useReturnFocus } from "@/design/Dialog";
import { IconButton } from "@/design/IconButton";
import { cn } from "@/lib/utils";
import { tx } from "@/i18n";

export const Sheet = DialogPrimitive.Root;
export const SheetTrigger = DialogPrimitive.Trigger;
export const SheetClose = DialogPrimitive.Close;

export function SheetContent({ title, description, hideClose, className, children, hideTitle = false }: {
  title: string; description?: React.ReactNode; hideClose?: boolean; className?: string; children?: React.ReactNode;
  /** Keep the title for screen readers only (the navigation menu). */
  hideTitle?: boolean;
}) {
  const focus = useReturnFocus();
  return (
    <DialogPrimitive.Portal>
      <Scrim />
      <DialogPrimitive.Content
        {...(description ? {} : { "aria-describedby": undefined })}
        {...focus}
        data-testid="sheet"
        className={cn(
          "fixed z-50 flex flex-col gap-6 bg-canvas p-8 outline-none",
          "inset-x-0 bottom-0 max-h-[90dvh] border-t-[1.5px] border-rule-strong",
          "sm:inset-x-auto sm:inset-y-0 sm:end-0 sm:h-full sm:max-h-none sm:w-[min(560px,100vw)] sm:border-t-0 sm:border-s-[1.5px]",
          "transition-[opacity,translate] duration-[220ms] ease-(--ease) starting:translate-y-2 starting:opacity-0 sm:starting:translate-x-2 sm:starting:translate-y-0",
          className,
        )}
      >
        {hideTitle ? (
          <div className="flex justify-end">
            <DialogPrimitive.Title className="sr-only">{title}</DialogPrimitive.Title>
            {hideClose ? null : <DialogPrimitive.Close asChild><IconButton icon="x" label={tx("Close")} size="sm" /></DialogPrimitive.Close>}
          </div>
        ) : (
          <OverlayHeading title={title} description={description} hideClose={hideClose} />
        )}
        <div className="flex min-h-0 flex-1 flex-col overflow-y-auto">{children}</div>
      </DialogPrimitive.Content>
    </DialogPrimitive.Portal>
  );
}
