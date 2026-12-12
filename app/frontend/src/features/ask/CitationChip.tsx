import { useQueryClient } from "@tanstack/react-query";
import { keys } from "@/api/keys";
import { Button, Chip, Tooltip } from "@/design";
import type { Citation, Transcript } from "@/contracts/_generated";
import { formatTime, langAttr } from "@/lib/format";
import { tx } from "@/i18n";

export interface CitationHandlers {
  /** A transcript or chapter chip: seek to `start` and highlight `segment_refs`. A frame chip: open the frame, seek to its start. */
  onCitation: (citation: Citation) => void;
  /** "Look closer" on a frame chip: ask a follow-up with the frame image attached (AC-7). */
  onLookCloser?: (citation: Citation) => void;
}

/** The transcript lines a chip points at, from the transcript already loaded on the page (no extra request). */
function Preview({ citation }: { citation: Citation }) {
  const qc = useQueryClient();
  if (citation.frame_id && citation.thumb_url) {
    return <img src={citation.thumb_url} alt="" className="h-28 w-48 rounded-sm object-cover" />;
  }
  const transcript = qc.getQueryData<Transcript>(keys.transcript(citation.video_id, "orig"));
  const lines = (transcript?.segments ?? []).filter((s) => s.end >= citation.start && s.start <= citation.end).slice(0, 4);
  if (lines.length === 0) return <span className="tabular">{formatTime(citation.start)} to {formatTime(citation.end)}</span>;
  return (
    <span className="block space-y-1">
      {lines.map((s) => (
        <span key={s.segment_id} className="block"><span className="tabular me-2">{formatTime(s.start)}</span><span lang={langAttr(s.language)}>{s.text}</span></span>
      ))}
    </span>
  );
}

/** Library-scope chips name their video (WF-04 section 9). Hover or focus previews the moment before jumping. */
export function CitationChip({ citation, onCitation, onLookCloser, showTitle }: { citation: Citation } & CitationHandlers & { showTitle?: boolean }) {
  const time = formatTime(citation.start);
  const isFrame = !!citation.frame_id;
  return (
    <span className="inline-flex items-center gap-2 align-baseline">
      <Tooltip variant="preview" content={<Preview citation={citation} />}>
        <Chip
          size="citation" aria-label={isFrame ? tx("Open the slide at {time}", { time }) : tx("Play from {time}", { time })}
          data-citation={citation.key} data-start={citation.start} onClick={() => onCitation(citation)}
        >
          {isFrame && citation.thumb_url ? <img src={citation.thumb_url} alt="" className="h-4 w-7 rounded-sm object-cover" loading="lazy" /> : null}
          <span>{time}</span>
          {showTitle && citation.video_title ? <span className="max-w-32 truncate" lang="en">{citation.video_title}</span> : null}
        </Chip>
      </Tooltip>
      {isFrame && onLookCloser ? (
        <Button variant="text" size="sm" aria-label={tx("Look closer at the slide at {time}", { time })} onClick={() => onLookCloser(citation)}>{tx("Look closer")}</Button>
      ) : null}
    </span>
  );
}
