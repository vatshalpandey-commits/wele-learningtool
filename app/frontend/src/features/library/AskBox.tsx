import { useId, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import type { VideoSummary } from "@/contracts/_generated";
import { Button, Input, Label } from "@/design";
import { cn } from "@/lib/utils";
import { suggestionsFor, useChaptersOf } from "./suggestions";
import { tx } from "@/i18n";

/**
 * The hero question field of Learn (AUDIT_AND_UI_BLUEPRINT 5.6.6, 6.1): no box, a 1.5 px rule under it. Typing shows the
 * lectures and chapters that match; the learner can jump straight to one, or send the question to the library.
 */
export function AskBox({ videos, onAsk, onHistory, anyReady, loading = false }: {
  videos: VideoSummary[]; onAsk: (text: string) => void; onHistory: () => void; anyReady: boolean;
  /** While the lectures load, the hint stays away: it would appear and vanish, moving the page (layout shift). */
  loading?: boolean;
}) {
  const [text, setText] = useState("");
  const [focused, setFocused] = useState(false);
  const [active, setActive] = useState(-1);
  const navigate = useNavigate();
  const listId = useId();
  const ready = useMemo(() => videos.filter((v) => v.status === "ready" && v.chapters_ready).slice(0, 40).map((v) => v.video_id), [videos]);
  const chapters = useChaptersOf(ready, focused);
  const options = suggestionsFor(text, videos, chapters.map((q) => q.data));
  const open = focused && options.length > 0;
  const submit = () => { if (active >= 0 && options[active]) navigate(options[active].to); else if (text.trim()) { onAsk(text); setText(""); } };
  return (
    <form
      className="flex flex-col gap-6"
      onSubmit={(e) => { e.preventDefault(); submit(); }}
      // M12: close only when focus leaves the form; no timer, so a click on a suggestion is never lost
      onBlur={(e) => { if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setFocused(false); }}
    >
      <div className="relative">
        <Label htmlFor="library-ask" className="sr-only">{tx("Ask across your lectures")}</Label>
        <Input
          id="library-ask" variant="hero" value={text} disabled={!anyReady} autoComplete="off" maxLength={2000}
          role="combobox" aria-expanded={open} aria-controls={listId} aria-autocomplete="list"
          aria-describedby={anyReady || loading ? undefined : `${listId}-hint`}
          aria-activedescendant={open && active >= 0 ? `${listId}-${active}` : undefined}
          onChange={(e) => { setText(e.target.value); setActive(-1); }}
          onFocus={() => setFocused(true)}
          onKeyDown={(e) => {
            if (!open) return;
            if (e.key === "ArrowDown") { e.preventDefault(); setActive((a) => Math.min(options.length - 1, a + 1)); }
            if (e.key === "ArrowUp") { e.preventDefault(); setActive((a) => Math.max(-1, a - 1)); }
            if (e.key === "Escape") setActive(-1);
          }}
          placeholder={tx("What did any lecture say about dropout?")}
        />
        {anyReady || loading ? null : <p id={`${listId}-hint`} className="t-small mt-3">{tx("Add a lecture first, then ask it anything")}</p>}
        {/* M12: always in the DOM, so aria-controls names a real element; hidden while closed */}
        <ul
          id={listId} role="listbox" aria-label={tx("Lectures and chapters that match")} data-testid="ask-suggestions" hidden={!open}
          className="absolute inset-x-0 top-full z-30 mt-1 m-0 list-none overflow-hidden rounded-md border border-ink bg-canvas p-1"
        >
          {options.map((o, i) => (
            <li
              key={o.id} id={`${listId}-${i}`} role="option" aria-selected={i === active}
              className={cn("t-small flex min-h-11 cursor-pointer items-center justify-between gap-4 rounded-sm px-3 text-ink", i === active && "bg-surface")}
              onMouseDown={(e) => { e.preventDefault(); navigate(o.to); }} onMouseEnter={() => setActive(i)}
            >
              <span className="truncate font-medium">{o.label}</span><span className="shrink-0 truncate">{o.detail}</span>
            </li>
          ))}
        </ul>
      </div>
      <div className="flex flex-wrap items-center gap-6">
        <Button type="submit" disabled={!text.trim() || !anyReady}>{tx("Ask")}</Button>
        <Button type="button" variant="text" onClick={onHistory}>{tx("Past questions")}</Button>
      </div>
    </form>
  );
}
