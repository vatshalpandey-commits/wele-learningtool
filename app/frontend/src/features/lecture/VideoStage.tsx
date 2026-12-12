import { useEffect, useRef, useState, type ReactNode } from "react";
import type { TranscriptView } from "@/api/keys";
import { cn } from "@/lib/utils";
import { CAPTION_VIEWS } from "./Transport";
import { tx } from "@/i18n";

/**
 * The video stage (AUDIT_AND_UI_BLUEPRINT 5.6.11, fix M8): one wrapper `[data-stage]` holding the native `<video>`, the
 * caption notice and, in full screen, the controls. Full screen targets this wrapper, so the controls and the notice come
 * along. Black (`--stage`), 6 px radius, no border; at most 56 % of the window in Watch, 72 % in Focus.
 *
 * Each transcript view has one `<track>` (I20). The tracks stay for the whole visit: choosing a caption language only
 * changes which track is `showing`, so the video is never reloaded. A track is fetched only when shown, so no translation
 * starts until someone asks for that language. A translated view still being made answers 409, and the browser gives up
 * on that track for good: the page says the captions are being prepared (`captionsPending`), and a new `captionsVersion`
 * mounts the tracks again so they load.
 */
export function VideoStage({ videoId, poster, title, captions, videoRef, onClick, originalLang = "en", captionsPending = false, captionsVersion = 0, focus = false, controls }: {
  videoId: string; poster?: string; title: string; captions: TranscriptView | null;
  /** The language of the "Original" track, so assistive technology reads it with the right pronunciation. */
  originalLang?: string;
  videoRef: React.RefObject<HTMLVideoElement | null>; onClick?: () => void;
  /** The chosen view is still being translated. */
  captionsPending?: boolean;
  /** Changes when the chosen view's transcript changes (for example its translation became ready). */
  captionsVersion?: number;
  /** Focus mode: the video may take more of the window. */
  focus?: boolean;
  /** The transport and seek bar, shown inside the stage only in full screen. */
  controls?: ReactNode;
}) {
  const stage = useRef<HTMLDivElement>(null);
  const [full, setFull] = useState(false);
  useEffect(() => {
    const on = () => setFull(!!stage.current && document.fullscreenElement === stage.current);
    document.addEventListener("fullscreenchange", on);
    return () => document.removeEventListener("fullscreenchange", on);
  }, []);
  useEffect(() => {
    const tracks = videoRef.current?.textTracks;
    if (!tracks) return;
    // The browser picks a track of its own when tracks are added (Chrome turns on one in the reader's language), so the
    // choice is applied again whenever the tracks change; otherwise two caption tracks showed at once after a reload.
    const apply = () => {
      for (let i = 0; i < tracks.length; i++) {
        const mode = tracks[i].label === captions && !captionsPending ? "showing" : "disabled";
        if (tracks[i].mode !== mode) tracks[i].mode = mode;
      }
    };
    apply();
    tracks.addEventListener?.("addtrack", apply);
    tracks.addEventListener?.("change", apply);
    return () => { tracks.removeEventListener?.("addtrack", apply); tracks.removeEventListener?.("change", apply); };
  }, [captions, captionsPending, captionsVersion, videoRef]);
  const label = CAPTION_VIEWS.find((c) => c.view === captions);
  return (
    <div ref={stage} data-stage className={cn("relative flex flex-col overflow-hidden bg-stage", full ? "h-full" : "rounded-sm")}>
      <div className="relative flex min-h-0 flex-1 items-center justify-center">
        <video
          ref={videoRef} src={`/media/videos/${videoId}/play`} poster={poster} preload="metadata" playsInline
          className={cn("mx-auto w-full", full ? "h-full max-h-none" : focus ? "max-h-[72dvh]" : "max-h-[56dvh]")}
          onClick={onClick} aria-label={tx("Video: {title}", { title })} data-testid="video"
        >
          {CAPTION_VIEWS.map((c) => (
            <track key={`${c.view}-${captionsVersion}`} kind="subtitles" label={c.view} srcLang={c.view === "orig" ? originalLang : c.lang} src={`/api/v1/videos/${videoId}/captions.vtt?view=${c.view}`} data-view={c.view} data-active={captions === c.view || undefined} />
          ))}
        </video>
        {captions && captionsPending && label ? (
          // On the black stage: the dark theme's ink, so it reads in both themes
          <p role="status" className="dark t-small pointer-events-none absolute inset-x-0 bottom-3 mx-auto w-fit max-w-[90%] rounded-sm bg-stage/75 px-3 py-1.5 text-ink">
            {tx("Preparing captions in")}{" "}<span lang={label.lang}>{label.label}</span>{tx(". They appear here when they are ready.")}
          </p>
        ) : null}
      </div>
      {full && controls ? <div className="dark bg-stage px-6 pb-4" data-testid="stage-controls">{controls}</div> : null}
    </div>
  );
}
