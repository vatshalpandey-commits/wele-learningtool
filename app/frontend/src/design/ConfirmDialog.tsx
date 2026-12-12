/**
 * Asks before anything that cannot be undone (AUDIT_AND_UI_BLUEPRINT 5.6.10). The title says what will happen; the
 * confirm button names the action; the cancel button says "Keep it".
 */
import type * as React from "react";
import { Button } from "@/design/Button";
import { Dialog, DialogActions, DialogClose, DialogContent } from "@/design/Dialog";
import { tx } from "@/i18n";

export function ConfirmDialog({ open, onOpenChange, title, description, confirm, cancel = tx("Keep it"), destructive = true, onConfirm, busy, children }: {
  open: boolean; onOpenChange: (open: boolean) => void; title: string; description?: React.ReactNode; confirm: string;
  cancel?: string; destructive?: boolean; onConfirm: () => void; busy?: boolean; children?: React.ReactNode;
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent title={title} description={description}>
        {children}
        <DialogActions>
          <DialogClose asChild><Button variant="secondary">{cancel}</Button></DialogClose>
          <Button variant={destructive ? "danger" : "primary"} busy={busy} onClick={onConfirm}>{confirm}</Button>
        </DialogActions>
      </DialogContent>
    </Dialog>
  );
}
