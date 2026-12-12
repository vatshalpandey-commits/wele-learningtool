import { Link } from "react-router-dom";
import { toast } from "sonner";
import { ApiError } from "@/api/client";
import { useRenameVideo } from "@/api/hooks";
import type { VideoSummary } from "@/contracts/_generated";
import { Button, Eyebrow, InlineEdit, TextTab, TextTabs, TextTabsList, buttonClass } from "@/design";
import { formatTime, langAttr, languageName } from "@/lib/format";
import { messageFor } from "@/lib/messages";
import { tx } from "@/i18n";

/**
 * The top of the lecture screen (AUDIT_AND_UI_BLUEPRINT 6.2): "← All lectures" and Focus on one line, the eyebrow
 * "Lecture · <language> · <duration>", and the title as the page's one h1, renamed in place. Watch · Read (F4, key R) and
 * Focus sit on the right once the lecture is ready; Focus belongs to Watch only.
 */
export type Layout = "watch" | "read";

export function LectureHeader({ video, ready, focus, onFocus, layout = "watch", onLayout }: {
  video: VideoSummary;
  ready: boolean;
  focus: boolean;
  onFocus: (focus: boolean) => void;
  layout?: Layout;
  onLayout?: (layout: Layout) => void;
}) {
  const rename = useRenameVideo();
  const language = video.languages.length > 1 ? tx("Mixed languages") : languageName(video.languages[0] ?? video.primary_language ?? "en");
  return (
    <header className="flex flex-col">
      <div className="flex min-h-9 items-center justify-between gap-6">
        {!focus ? <Link to="/" className={buttonClass("text", "sm")}>{tx("← All lectures")}</Link> : <span />}
        {ready ? (
          <div className="flex items-center gap-6">
            {onLayout && !focus ? (
              <TextTabs value={layout} onValueChange={(v) => onLayout(v as Layout)}>
                <TextTabsList aria-label={tx("Watch or Read")} className="border-b-0">
                  <TextTab value="watch" aria-keyshortcuts="R">{tx("Watch")}</TextTab>
                  <TextTab value="read" aria-keyshortcuts="R">{tx("Read")}</TextTab>
                </TextTabsList>
              </TextTabs>
            ) : null}
            {layout === "watch" ? (
              <Button variant="text" size="sm" aria-pressed={focus} aria-keyshortcuts="Z" onClick={() => onFocus(!focus)}>{focus ? tx("Leave focus") : tx("Focus")}</Button>
            ) : null}
          </div>
        ) : null}
      </div>
      <Eyebrow className="mt-6">{tx("Lecture ·")}{" "}<span lang={video.languages.length > 1 ? "en" : video.languages[0]}>{language}</span>{video.duration_s != null ? <> · <span className="tabular">{formatTime(video.duration_s)}</span></> : null}</Eyebrow>
      <h1 className="t-page mt-6" lang={langAttr(video.primary_language)}>
        <InlineEdit
          value={video.title} label={tx("Lecture name")}
          onSave={(value) => rename.mutate({ videoId: video.video_id, title: value }, { onError: (er) => toast.error(messageFor(er instanceof ApiError ? er.code : null, tx("The name was not saved. Try again."))) })}
        />
      </h1>
    </header>
  );
}
