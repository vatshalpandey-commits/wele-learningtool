import { useState } from "react";
import type { Answer, Citation } from "@/contracts/_generated";
import { CitationChip, type CitationHandlers } from "./CitationChip";
import { plural, tx } from "@/i18n";

/** "Based on 3 moments": the evidence behind the answer, which the student can open (ADR-0018 P-5). */
export function Evidence({ answer, library, handlers }: { answer: Answer; library: boolean; handlers: CitationHandlers }) {
  const [open, setOpen] = useState(false);
  const unique = new Map<string, Citation>();
  for (const s of answer.sentences) for (const c of s.citations) unique.set(`${c.video_id}:${c.start}:${c.frame_id ?? ""}`, c);
  const n = unique.size;
  if (n === 0) return null;
  return (
    <div className="t-small" data-testid="evidence">
      <button type="button" className="inline-target font-medium text-ink underline decoration-1 underline-offset-4 hover:text-accent-text" aria-expanded={open} onClick={() => setOpen(!open)}>
        {plural(n, "Based on 1 moment", "Based on {count} moments")}
      </button>
      {answer.low_confidence ? <span>{tx(", and the match is loose. Play it to check.")}</span> : null}
      {open ? (
        <span className="mt-2 flex flex-wrap gap-2">
          {[...unique.values()].sort((a, b) => a.start - b.start).map((c) => <CitationChip key={`${c.video_id}-${c.key}`} citation={c} showTitle={library} {...handlers} />)}
        </span>
      ) : null}
    </div>
  );
}
