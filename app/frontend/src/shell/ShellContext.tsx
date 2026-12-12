import { useQueryClient } from "@tanstack/react-query";
import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { toast } from "sonner";
import { hub } from "@/api/events";
import { syncNotes } from "@/lib/store/notesSync";
import { applyEvent } from "@/api/sseCache";
import type { VideoPage, VideoSummary } from "@/contracts/_generated";
import { plural, tx } from "@/i18n";

interface Shell {
  helpOpen: boolean;
  setHelpOpen: (open: boolean) => void;
}

const ShellContext = createContext<Shell | null>(null);

export function useShell(): Shell {
  const value = useContext(ShellContext);
  if (!value) throw new Error("useShell must be used inside <ShellProvider>");
  return value;
}

function titleOf(qc: ReturnType<typeof useQueryClient>, videoId: string | null): string {
  if (!videoId) return "A video";
  const lists = qc.getQueriesData<{ pages: VideoPage[] }>({ queryKey: ["videos", "list"] });
  for (const [, data] of lists) {
    for (const page of data?.pages ?? []) {
      const found = page.items.find((v: VideoSummary) => v.video_id === videoId);
      if (found) return found.title;
    }
  }
  return "A video";
}

export function ShellProvider({ children }: { children: ReactNode }) {
  const qc = useQueryClient();
  const [helpOpen, setHelpOpen] = useState(false);

  useEffect(() => {
    // Every event updates the query cache; the ones that finish background work also raise a toast (UX_FOUNDATIONS).
    const stop = hub.subscribe((event) => {
      applyEvent(qc, event);
      const data = event.data as { scope?: string; new?: string; job_type?: string; code?: string; message?: string };
      if (event.type === "status_changed" && data.scope === "video" && data.new === "ready") {
        toast.success(tx("{v1} is ready", { v1: titleOf(qc, event.video_id) }));
      } else if (event.type === "status_changed" && data.scope === "job" && data.job_type === "translate_transcript" && data.new === "succeeded") {
        toast.success(tx("The translated transcript is ready"));
      } else if (event.type === "status_changed" && data.scope === "video" && data.new === "failed") {
        toast.error(tx("{v1} failed", { v1: titleOf(qc, event.video_id) }));
      } else if (event.type === "near_duplicate_detected") {
        toast.warning(tx("A video looks like one already in your library. It needs your decision."));
      }
    });
    const moved = (count: number) => toast.success(plural(count, "Your note is now saved with your library.", "Your {count} notes are now saved with your library."));
    const stopReconnect = hub.onReconnect(() => {
      void qc.invalidateQueries(); // refetch the visible lists once
      void syncNotes(moved); // ADR-0025: send what waited while WeLe was unreachable
    });
    hub.connect({}); // H4: one unfiltered stream for the whole app, kept across screens
    void syncNotes(moved); // ADR-0025: notes and resume positions live with the library
    return () => {
      stop();
      stopReconnect();
      hub.close();
    };
  }, [qc]);

  const value = useMemo<Shell>(
    () => ({ helpOpen, setHelpOpen }),
    [helpOpen],
  );
  return <ShellContext.Provider value={value}>{children}</ShellContext.Provider>;
}
