/**
 * A centred dialog (AUDIT_AND_UI_BLUEPRINT 5.6.10): canvas fill, 1 px ink border, 12 px radius, 32 px padding, no
 * shadow, a flat scrim. The close button is the circular `X` at the top right. Actions go in `DialogActions`.
 */
import * as DialogPrimitive from "@radix-ui/react-dialog";
import { useRef } from "react";
import type * as React from "react";
import { IconButton } from "@/design/IconButton";
import { cn } from "@/lib/utils";
import { tx } from "@/i18n";

export const Dialog = DialogPrimitive.Root;
export const DialogTrigger = DialogPrimitive.Trigger;
export const DialogClose = DialogPrimitive.Close;

export function Scrim() {
  return <DialogPrimitive.Overlay className="fixed inset-0 z-50 bg-(--scrim)" data-testid="scrim" />;
}

/**
 * D6: focus goes back to what had it when the overlay opened. Radix returns focus only to its own Trigger; the screens
 * open most overlays from a plain button (or mount them only while open), so this remembers the element instead.
 */
export function useReturnFocus() {
  const from = useRef<HTMLElement | null>(null);
  return {
    onOpenAutoFocus: () => { from.current = document.activeElement instanceof HTMLElement ? document.activeElement : null; },
    onCloseAutoFocus: (event: Event) => {
      const el = from.current;
      from.current = null;
      if (el && el.isConnected && el !== document.body) { event.preventDefault(); el.focus(); }
    },
  };
}

/** The title row shared by dialogs and sheets. */
export function OverlayHeading({ title, description, hideClose }: { title: string; description?: React.ReactNode; hideClose?: boolean }) {
  return (
    <div className="flex items-start justify-between gap-4">
      <div className="flex min-w-0 flex-col gap-2">
        <DialogPrimitive.Title className="t-title">{title}</DialogPrimitive.Title>
        {description ? <DialogPrimitive.Description className="t-body">{description}</DialogPrimitive.Description> : null}
      </div>
      {hideClose ? null : <DialogPrimitive.Close asChild><IconButton icon="x" label={tx("Close")} size="sm" /></DialogPrimitive.Close>}
    </div>
  );
}

export function DialogContent({ title, description, hideClose, className, children, full = false }: {
  title: string; description?: React.ReactNode; hideClose?: boolean; className?: string; children?: React.ReactNode;
  /** The full-window variant (Slides only): no radius, no border. */
  full?: boolean;
}) {
  const focus = useReturnFocus();
  return (
    <DialogPrimitive.Portal>
      <Scrim />
      <DialogPrimitive.Content
        {...(description ? {} : { "aria-describedby": undefined })}
        {...focus}
        className={cn(
          "fixed z-50 flex flex-col gap-6 overflow-y-auto bg-canvas p-8 outline-none",
          full
            ? "inset-0"
            : "top-1/2 left-1/2 max-h-[90dvh] w-[min(560px,calc(100vw-32px))] -translate-x-1/2 -translate-y-1/2 rounded-lg border border-ink",
          className,
        )}
      >
        <OverlayHeading title={title} description={description} hideClose={hideClose} />
        {children}
      </DialogPrimitive.Content>
    </DialogPrimitive.Portal>
  );
}

/** The action row at the bottom of a dialog: `secondary` then `primary` (or `danger`), right-aligned. */
export function DialogActions({ children, className }: { children: React.ReactNode; className?: string }) {
  return <div className={cn("flex flex-wrap justify-end gap-4", className)}>{children}</div>;
}
