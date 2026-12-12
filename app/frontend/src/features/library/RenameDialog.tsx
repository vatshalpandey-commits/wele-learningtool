import { useState } from "react";
import { toast } from "sonner";
import { ApiError } from "@/api/client";
import { useRenameVideo } from "@/api/hooks";
import type { VideoSummary } from "@/contracts/_generated";
import { Button, Dialog, DialogActions, DialogClose, DialogContent, Field, Input } from "@/design";
import { messageFor } from "@/lib/messages";
import { tx } from "@/i18n";

export function RenameDialog({ video, onClose }: { video: VideoSummary; onClose: () => void }) {
  const [title, setTitle] = useState(video.title);
  const rename = useRenameVideo();
  return (
    <Dialog open onOpenChange={(open) => { if (!open) onClose(); }}>
      <DialogContent title={tx("Rename lecture")}>
        <form
          className="flex flex-col gap-6"
          onSubmit={(e) => {
            e.preventDefault();
            rename.mutate({ videoId: video.video_id, title: title.trim() }, {
              onSuccess: onClose,
              onError: (er) => toast.error(messageFor(er instanceof ApiError ? er.code : null, tx("The name was not saved. Try again."))),
            });
          }}
        >
          <Field label={tx("Title")}><Input value={title} onChange={(e) => setTitle(e.target.value)} maxLength={200} autoFocus /></Field>
          <DialogActions>
            <DialogClose asChild><Button variant="secondary">{tx("Cancel")}</Button></DialogClose>
            <Button type="submit" busy={rename.isPending} disabled={!title.trim()}>{tx("Rename")}</Button>
          </DialogActions>
        </form>
      </DialogContent>
    </Dialog>
  );
}
