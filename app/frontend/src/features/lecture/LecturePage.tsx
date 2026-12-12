import { ChevronsLeft } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { toast } from "sonner";
import { ApiError } from "@/api/client";
import { useChapters, useFrames, useTranscript, useVideo } from "@/api/hooks";
import type { TranscriptView } from "@/api/keys";
import type { Answer, Chapter, Citation, FrameSummary, QaTurn, QuizCard, SingleLanguage } from "@/contracts/_generated";
import { Eyebrow, IconButton, PageIntro, Sheet, SheetContent, Skeleton, TextTab, TextTabs, TextTabsContent, TextTabsList, TranscriptSkeleton, VideoSkeleton, buttonClass } from "@/design";
import { QuestionPanel, createAskRequests, type AskRequest, type QuestionPanelHandle } from "@/features/ask";
import { CHECK_MIN_CHAPTER_S, ChapterCheck, CheckOffer, QuizSheet, chapterChecksOn } from "@/features/quiz";
import { formatTime, langAttr } from "@/lib/format";
import { readPref, writePref } from "@/lib/prefs";
import { NOTES_EVENT, NOTE_NOT_SAVED, addNote, readNotes, type Note } from "@/lib/store/notes";
import { readResume, resumePoint } from "@/lib/store/resume";
import { cn } from "@/lib/utils";
import { LectureHeader, type Layout } from "./LectureHeader";
import { NotesTab, type NotesTabHandle } from "./NotesTab";
import { ChaptersTab } from "./OutlineTab";
import { activeChapterIndex, activeFrame } from "./player/sync";
import { usePlayer } from "./player/usePlayer";
import { Processing } from "./Processing";
import { ReadingMode } from "./ReadingMode";
import { ChapterLine, OutlineCount, Seekbar } from "./Seekbar";
import { SlidesOnly } from "./SlidesOnly";
import { SlideStrip } from "./SlideStrip";
import { SlideTab } from "./SlidesTab";
import { TranscriptTab } from "./TranscriptTab";
import { Transport } from "./Transport";
import { useLectureKeys } from "./useLectureKeys";
import { useResume } from "./useResume";
import { VideoStage } from "./VideoStage";
import { tx } from "@/i18n";

type TabId = "outline" | "transcript" | "slides" | "notes" | "ask";
const TABS_IN_ORDER: TabId[] = ["outline", "transcript", "slides", "notes"]; // keys 1 to 4 (F5)

/** Watch or Read (F4), remembered per learner. ADR-0018's old "study" layout reads as "watch". */
function readLayout(): Layout {
  return readPref<string>("layout", "watch") === "read" ? "read" : "watch";
}

function useNarrow(): boolean {
  const [narrow, setNarrow] = useState(() => window.matchMedia?.("(max-width: 1023px)").matches ?? false);
  useEffect(() => {
    const query = window.matchMedia?.("(max-width: 1023px)");
    if (!query) return;
    const on = () => setNarrow(query.matches);
    query.addEventListener("change", on);
    return () => query.removeEventListener("change", on);
  }, []);
  return narrow;
}

/** While the lecture's details load (6.2, L): header lines, a 16:9 block and six transcript lines; three lines for the ask column. */
function LectureSkeleton() {
  return (
    <div className="page h-screen-below-bar" role="status" aria-label={tx("Opening the lecture")}>
      <div className="flex flex-col gap-8 pt-8 lg:grid lg:grid-cols-12 lg:pt-16">
        <div className="flex flex-col gap-6 lg:col-span-7"><Skeleton className="h-3 w-24" /><Skeleton className="h-10 w-2/3" /><VideoSkeleton /><TranscriptSkeleton /></div>
        <div className="hidden lg:col-span-5 lg:block"><TranscriptSkeleton rows={3} /></div>
      </div>
    </div>
  );
}

/**
 * One lecture (AUDIT_AND_UI_BLUEPRINT 6.2, Watch mode). It lives for one lecture only: the route mounts it with
 * `key={videoId}` (C1), so everything that belongs to a lecture starts fresh when another lecture opens.
 *
 * Split B: the work column (7) holds the header, the video, its controls, the slide strip and the four tabs; the ask
 * column (5) holds the question panel, its composer pinned at the bottom. The page is the window's height under the top
 * bar (M7) and each column scrolls by itself. Under 1024 px the tabs sit at the bottom of the window and Ask is a fifth tab.
 * Focus (Z) hides the ask column, the tabs and the slide strip and centres the video.
 */
export function Player({ videoId }: { videoId: string }) {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const detail = useVideo(videoId);
  const video = detail.data?.video;
  const ready = video?.status === "ready";
  // A link to a moment (?t=) wins; otherwise the lecture continues where this learner left it.
  const linked = useMemo(() => (params.get("t") ? Number(params.get("t")) : null), []); // eslint-disable-line react-hooks/exhaustive-deps
  const resumed = useMemo(() => (linked === null ? resumePoint(readResume(videoId)) : null), []); // eslint-disable-line react-hooks/exhaustive-deps
  const startAt = Number.isFinite(linked as number) ? linked : resumed;
  const player = usePlayer(video?.duration_s ?? null, Number.isFinite(startAt as number) ? startAt : null, ready);
  const frames = useFrames(videoId, ready);
  const frameList = useMemo(() => frames.data?.frames ?? [], [frames.data]);
  const narrow = useNarrow();
  const [tab, setTab] = useState<TabId>(() => (params.get("frame") ? "slides" : "outline"));
  const [view, setView] = useState<TranscriptView>("orig");
  const [captions, setCaptions] = useState<TranscriptView | null>(null);
  // A translated caption view may still be in the making: watch its transcript to say so, and to load it when ready.
  const captionTranscript = useTranscript(videoId, captions ?? "orig", !!captions && captions !== "orig" && ready);
  const captionsPending = !!captions && captions !== "orig" && captionTranscript.data?.status === "translating";
  const [pinned, setPinned] = useState<string | null>(params.get("frame"));
  const [highlight, setHighlight] = useState<string[]>([]);
  const requests = useMemo(() => createAskRequests(), []); // questions for the panel, each asked once (H2)
  const [quiz, setQuiz] = useState<{ nonce: number; aroundS: number | null } | null>(null);
  const [slidesOnly, setSlidesOnly] = useState(false);
  const [focus, setFocus] = useState(false);
  const [layout, setLayoutState] = useState<Layout>(readLayout);
  const setLayout = useCallback((next: Layout) => { setLayoutState(next); writePref("layout", next); if (next === "read") setFocus(false); }, []);
  const [askOpen, setAskOpen] = useState(false); // the Ask sheet of Read mode (F4)
  // ADR-0031: on wide windows the questions are a side panel that can be put away to a strip at the edge; remembered.
  const [askDocked, setAskDockedState] = useState(() => readPref<boolean>("ask_panel_open", true) !== false);
  const setAskDocked = useCallback((open: boolean) => { setAskDockedState(open); writePref("ask_panel_open", open); }, []);
  const panel = useRef<QuestionPanelHandle>(null);
  const notesRef = useRef<NotesTabHandle>(null);
  const [noteCount, setNoteCount] = useState(0);
  const [notes, setNotes] = useState<Note[]>(() => readNotes(videoId));

  useEffect(() => { if (video?.title) document.title = `${video.title} · WeLe`; }, [video?.title]);
  useEffect(() => {
    const on = (e: Event) => { if ((e as CustomEvent<{ videoId: string }>).detail?.videoId === videoId) setNotes(readNotes(videoId)); };
    window.addEventListener(NOTES_EVENT, on);
    return () => window.removeEventListener(NOTES_EVENT, on);
  }, [videoId]);

  // F3: when a chapter of 45 s or more is finished by watching, offer a check (unless the learner switched it off)
  const [offer, setOffer] = useState<Chapter | null>(null);
  const [checking, setChecking] = useState<Chapter | null>(null);
  const onChapterDone = useCallback((c: Chapter) => { if (chapterChecksOn() && c.end - c.start >= CHECK_MIN_CHAPTER_S) setOffer(c); }, []);
  const dismissOffer = useCallback(() => setOffer(null), []);

  const told = useRef(false);
  useEffect(() => {
    if (!ready || told.current || resumed === null) return;
    told.current = true;
    toast(tx("Continuing from {v1}", { v1: formatTime(resumed) }), { action: { label: tx("Start over"), onClick: () => player.seek(0) } });
  }, [ready, resumed]); // eslint-disable-line react-hooks/exhaustive-deps
  const chapterLang: SingleLanguage = view === "orig" ? "en" : view;
  const chapters = useChapters(videoId, chapterLang, ready);
  const chapterList = useMemo(() => chapters.data?.chapters ?? [], [chapters.data]);
  useResume(videoId, player, ready, chapterList, onChapterDone);
  // F1: when no outline could be made (failed, or no chapters), the tab selected by default becomes Transcript.
  const noOutline = (chapters.error instanceof ApiError && chapters.error.status === 409
    && (chapters.error.details as { chapters_status?: string }).chapters_status === "failed") || (!!chapters.data && chapterList.length === 0);
  const tabChosen = useRef(params.has("frame"));
  useEffect(() => { if (noOutline && !tabChosen.current) { tabChosen.current = true; setTab("transcript"); } }, [noOutline]);
  const chooseTab = useCallback((next: TabId) => { tabChosen.current = true; setTab(next); }, []);

  const seekTo = useCallback((t: number) => player.seek(t), [player]);
  const openFrame = useCallback((f: FrameSummary) => { setPinned(null); player.seek(f.span_start); setTab("slides"); }, [player]);
  const thumbAt = useCallback((t: number) => activeFrame(frameList, t)?.thumb_url, [frameList]);

  const onCitation = useCallback((c: Citation) => {
    if (c.video_id !== videoId) { navigate(`/videos/${c.video_id}?t=${Math.floor(c.start)}${c.frame_id ? `&frame=${c.frame_id}` : ""}`); return; }
    player.seek(c.start);
    if (c.frame_id) {
      setPinned(null);
      setTab("slides");
    } else {
      setHighlight(c.segment_refs);
      window.setTimeout(() => setHighlight([]), 6000);
      setTab(c.kind === "chapter" ? "outline" : "transcript");
    }
  }, [navigate, player, videoId]);

  const read = layout === "read" && ready;
  /** In Read mode the questions live in a sheet; in Watch, under 1024 px, in the Ask tab; on wide windows in the side panel. */
  const showAsk = useCallback(() => {
    if (read) setAskOpen(true);
    else if (narrow) chooseTab("ask");
    else { setFocus(false); setAskDocked(true); }
  }, [chooseTab, narrow, read, setAskDocked]);
  // F1: "Ask about this chapter" goes to the panel like every other handed-over question (H2), and shows it.
  const askAbout = useMemo(() => ({ push: (r: AskRequest) => { requests.push(r); showAsk(); } }), [requests, showAsk]);

  const handlers = useMemo(() => ({
    onCitation,
    onLookCloser: (c: Citation) => { if (c.frame_id) requests.push({ kind: "look", frameId: c.frame_id, atS: c.start }); showAsk(); },
  }), [onCitation, requests, showAsk]);

  const toNotes = useCallback((t: number, text: string, quote: string, thumb?: string) => {
    if (!addNote(videoId, t, text, Date.now(), { quote, thumb }).ok) { toast.error(NOTE_NOT_SAVED); return; } // C2: never "Added" when it was not
    toast.success(tx("Added to your notes at {v1}", { v1: formatTime(t) }), { action: { label: tx("Open notes"), onClick: () => setTab("notes") } });
  }, [videoId]);
  const onAddToNotes = useCallback((answer: Answer, turn: QaTurn) => {
    const first = answer.sentences[0]?.citations[0];
    const t = first && first.video_id === videoId ? first.start : player.getTime();
    toNotes(t, turn.question_text, answer.sentences.map((s) => s.text).join(" ").slice(0, 1200), first?.thumb_url ?? thumbAt(t));
  }, [player, thumbAt, toNotes, videoId]);
  const onQuizMe = useCallback((aroundS: number | null) => setQuiz({ nonce: Date.now(), aroundS }), []);
  const onPlayCard = useCallback((card: QuizCard) => {
    setQuiz(null);
    if (card.video_id !== videoId) navigate(`/videos/${card.video_id}?t=${Math.floor(card.citation.start)}`);
    else onCitation(card.citation);
  }, [navigate, onCitation, videoId]);

  // Keyboard shortcuts (F5): one handler per row of lib/shortcuts.ts; the shortcuts dialog lists the same rows.
  const onButton = (el: HTMLElement | null) => {
    const tag = el?.tagName;
    return tag === "BUTTON" || tag === "A" || el?.getAttribute("role") === "slider" || el?.getAttribute("role") === "menuitem";
  };
  useLectureKeys({
    play: (_key, el) => { if (onButton(el)) return false; player.toggle(); return true; },
    seek5: (key, el) => { if (el?.getAttribute("role") === "slider") return false; player.skip(key === "ArrowLeft" ? -5 : 5); return true; },
    seek10: (key) => { player.skip(key === "j" ? -10 : 10); return true; },
    slide: (key) => {
      if (read) setLayout("watch");
      const shown = frameList.find((f) => f.frame_id === pinned) ?? activeFrame(frameList, player.getTime());
      const index = shown ? frameList.findIndex((f) => f.frame_id === shown.frame_id) : -1;
      const next = frameList[key === "," ? index - 1 : index + 1];
      if (next) openFrame(next);
      return true;
    },
    chapter: (key) => {
      const index = activeChapterIndex(chapterList, player.getTime());
      const next = chapterList[key === "[" ? Math.max(0, index - 1) : index + 1];
      if (next) player.seek(next.start);
      return true;
    },
    // The tab keys and N in Read mode go back to Watch and open that tab: the tabs only exist there.
    panel: (key) => { setLayout("watch"); chooseTab(key === "o" ? "outline" : key === "t" ? "transcript" : "slides"); return true; },
    tab: (key) => { setLayout("watch"); chooseTab(TABS_IN_ORDER[Number(key) - 1]); return true; },
    ask: () => { showAsk(); window.setTimeout(() => panel.current?.focus(), 0); return true; },
    record: () => { showAsk(); window.setTimeout(() => panel.current?.toggleRecording(), 0); return true; },
    note: () => { setLayout("watch"); chooseTab("notes"); window.setTimeout(() => notesRef.current?.focus(), 0); return true; },
    focus: () => { if (read) return false; setFocus((f) => !f); return true; },
    leave: () => { if (!focus) return false; setFocus(false); return true; },
    read: () => { if (!ready) return false; setLayout(read ? "watch" : "read"); return true; },
  });

  if (detail.error instanceof ApiError && detail.error.status === 404) {
    return ( // 6.2, E: the "Not found" screen, about a lecture
      <div className="page">
        <div className="max-w-[560px] pt-24">
          <PageIntro eyebrow={tx("Not found")} title={tx("That lecture is not in your library")} lead={tx("It may have been deleted.")}
            action={<Link to="/" className={buttonClass("primary")}>{tx("Back to your lectures")}</Link>} />
        </div>
      </div>
    );
  }
  if (!video) return <LectureSkeleton />;

  const lang = langAttr(video.primary_language);
  const askPanel = (
    <QuestionPanel
      ref={panel} videoId={videoId} getTime={player.getTime} handlers={handlers} requests={requests}
      onAddToNotes={onAddToNotes} onQuizMe={onQuizMe}
      disabledReason={ready ? null : tx("You can ask questions as soon as this lecture is ready to study.")}
    />
  );
  const controls = (
    <>
      <Transport player={player} captions={captions} onCaptions={setCaptions} />
      <Seekbar player={player} chapters={chapterList} frames={frameList} onSeek={seekTo} notes={notes} videoId={videoId} />
    </>
  );
  const tabs = (
    <TextTabs value={tab} onValueChange={(v) => chooseTab(v as TabId)} className="mt-8 flex flex-col">
      <TextTabsList
        aria-label={tx("Lecture panels")}
        className={cn(narrow && "fixed inset-x-0 bottom-0 z-30 h-14 justify-around gap-0 px-2 border-t-[1.5px] border-b-0 border-rule-strong bg-canvas pb-[env(safe-area-inset-bottom)]")}
      >
        <TextTab value="outline" aria-keyshortcuts="O">{tx("Outline")}<OutlineCount videoId={videoId} chapters={chapterList} durationS={video.duration_s} /></TextTab>
        <TextTab value="transcript" aria-keyshortcuts="T">{tx("Transcript")}</TextTab>
        <TextTab value="slides" aria-keyshortcuts="S">{tx("Slides")}</TextTab>
        <TextTab value="notes" aria-keyshortcuts="N" count={noteCount > 0 ? noteCount : undefined}>{tx("Notes")}</TextTab>
        {narrow ? <TextTab value="ask">{tx("Ask")}</TextTab> : null}
      </TextTabsList>
      <TextTabsContent value="outline" className="pt-6">
        <ChaptersTab videoId={videoId} lang={chapterLang} player={player} onSeek={seekTo} requests={askAbout} onCheck={setChecking}
          renderCheck={(c) => (checking && Math.round(checking.start) === Math.round(c.start) ? <ChapterCheck videoId={videoId} chapter={c} onPlay={onPlayCard} /> : null)} />
      </TextTabsContent>
      <TextTabsContent value="transcript" className="h-screen-below-bar pt-6">
        <TranscriptTab videoId={videoId} player={player} onSeek={seekTo} view={view} onView={setView} highlight={highlight}
          onExplain={(text) => askAbout.push({ kind: "text", text: `Explain this part of the lecture: "${text}"` })}
          onQuote={(text, t) => toNotes(t, "", text, thumbAt(t))} />
      </TextTabsContent>
      <TextTabsContent value="slides" className="pt-6">
        <SlideTab
          videoId={videoId} player={player} frames={frameList} pinnedId={pinned}
          onPin={setPinned} onSelect={openFrame} onSlidesOnly={() => setSlidesOnly(true)}
          onLookCloser={(f) => askAbout.push({ kind: "look", frameId: f.frame_id, atS: f.span_start })}
        />
      </TextTabsContent>
      <TextTabsContent value="notes" className="pt-6" forceMount hidden={tab !== "notes"}>
        <NotesTab ref={notesRef} videoId={videoId} title={video.title} player={player} onSeek={seekTo} onCount={setNoteCount}
          currentThumb={() => thumbAt(player.getTime())} />
      </TextTabsContent>
      {narrow ? <TextTabsContent value="ask" className="h-screen-below-bar pt-6">{askPanel}</TextTabsContent> : null}
    </TextTabs>
  );

  const header = <LectureHeader video={video} ready={ready} focus={focus} onFocus={setFocus} layout={read ? "read" : "watch"} onLayout={setLayout} />;
  // Read mode (F4, 6.3) replaces both columns. The watch columns stay mounted but hidden, so the <video> keeps playing for
  // the mini player and the keys; the question panel moves into a sheet.
  // ADR-0031 (Watch): the lecture scrolls with the page, so there is one scroll bar for it and nothing below its end. On
  // wide windows the questions are a panel fixed to the right edge, or a narrow strip when put away; the page leaves room.
  const side = !narrow && !focus && !read;
  return (
    <div className={cn("relative", read && "h-screen-below-bar")} data-testid="player" data-focus={focus || undefined} data-layout={read ? "read" : "watch"}
      data-ask-panel={side ? (askDocked ? "open" : "closed") : undefined}>
      {read ? (
        <div className="flex h-full flex-col overflow-y-auto">
          <div className="page pt-8 lg:pt-16"><div className="mx-auto w-full max-w-[65ch]">{header}</div></div>
          <ReadingMode
            videoId={videoId} title={video.title} player={player} chapters={chapterList} view={view} onView={setView} onSeek={seekTo}
            onExplain={(text) => askAbout.push({ kind: "text", text: `Explain this part of the lecture: "${text}"` })}
            onQuote={(text, t) => toNotes(t, "", text, thumbAt(t))}
            onShowVideo={() => setLayout("watch")} onAsk={() => setAskOpen(true)}
          />
        </div>
      ) : null}
      {/* In Read mode only "hidden": a breakpoint display class (lg:grid) would show it again on wide windows */}
      <div className={read ? "hidden" : cn(side && (askDocked ? "pr-[min(28rem,40vw)]" : "pr-14"))}>
        <div className={cn("page relative pt-8 pb-16 lg:pt-16", narrow && "pb-24", focus && "max-w-[960px]")}>
          {!read ? header : null}
          {!ready ? <Processing videoId={videoId} /> : (
            <>
              <div className="mt-8">
                <VideoStage
                  videoId={videoId} poster={video.poster_url ?? undefined} title={video.title} captions={captions} videoRef={player.videoRef} onClick={player.toggle}
                  originalLang={lang} captionsPending={captionsPending} captionsVersion={captionsPending ? 1 : 0} focus={focus} controls={controls}
                />
              </div>
              {controls}
              <ChapterLine player={player} chapters={chapterList} />
              {offer && !focus && !read ? <CheckOffer title={offer.title} onDismiss={dismissOffer} onCheck={() => { setChecking(offer); setOffer(null); chooseTab("outline"); }} /> : null}
              {frameList.length > 0 && !focus && !read ? <SlideStrip player={player} frames={frameList} pinnedId={pinned} onOpen={openFrame} /> : null}
              {!focus && !read ? tabs : null}
            </>
          )}
        </div>
      </div>
      {side && askDocked ? (
        <aside id="ask-panel" className="fixed top-(--bar-h) right-0 bottom-0 z-20 flex w-[min(28rem,40vw)] flex-col border-l border-rule bg-canvas px-6 pt-6 pb-4"
          aria-label={tx("Questions")} data-testid="ask-panel">
          <div className="flex items-center justify-between gap-4">
            <Eyebrow>{tx("Ask this lecture")}</Eyebrow>
            <IconButton icon="panel-close" size="sm" label={tx("Put the questions away")} aria-controls="ask-panel" title={tx("Put the questions away")}
              onClick={() => setAskDocked(false)} />
          </div>
          <div className="mt-6 flex min-h-0 flex-1 flex-col">
            {ready ? askPanel : <p className="t-body" role="status">{tx("You can ask questions as soon as this lecture is ready to study.")}</p>}
          </div>
        </aside>
      ) : null}
      {side && !askDocked ? (
        <div className="fixed top-(--bar-h) right-0 bottom-0 z-20 flex w-14 flex-col items-center border-l border-rule bg-canvas pt-6" data-testid="ask-strip">
          <button type="button" onClick={() => { setAskDocked(true); window.setTimeout(() => panel.current?.focus(), 0); }}
            className="group flex flex-col items-center gap-4 rounded-full py-2 text-ink outline-none focus-visible:ring-2 focus-visible:ring-accent"
            aria-label={tx("Bring the questions back")} title={tx("Bring the questions back")}>
            <span aria-hidden className="inline-flex size-9 items-center justify-center rounded-full border border-cta group-hover:bg-cta group-hover:text-on-cta">
              <ChevronsLeft className="size-5" strokeWidth={1.5} />
            </span>
            <span aria-hidden className="t-eyebrow [writing-mode:vertical-rl]">{tx("Ask")}</span>
          </button>
        </div>
      ) : null}
      <QuizSheet videoId={videoId} request={quiz} onClose={() => setQuiz(null)} onPlay={onPlayCard} />
      {read ? (
        <Sheet open={askOpen} onOpenChange={setAskOpen}>
          <SheetContent title={tx("Ask this lecture")}>
            <div className="flex min-h-0 flex-1 flex-col">{askPanel}</div>
          </SheetContent>
        </Sheet>
      ) : null}
      <SlidesOnly open={slidesOnly} onOpenChange={setSlidesOnly} videoId={videoId} title={video.title} frames={frameList} onSeek={seekTo} />
    </div>
  );
}
