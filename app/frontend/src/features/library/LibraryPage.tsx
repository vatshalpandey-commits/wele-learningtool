import { useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { toast } from "sonner";
import { ApiError } from "@/api/client";
import { useCreateExport, useVideoAction, useVideos, type VideoFilters } from "@/api/hooks";
import { AskLibrarySheet, LIBRARY_STARTERS, createAskRequests } from "@/features/ask";
import { ReviewSection } from "@/features/quiz";
import { useAddLectures } from "@/features/uploads";
import {
  Button, Chip, ConfirmDialog, EmptyState, Field, Input, LectureRowSkeleton, Notice, PageIntro, Rule, Select, SplitLayout, TextTab,
  TextTabs, TextTabsContent, TextTabsList,
} from "@/design";
import { languageName } from "@/lib/format";
import { messageFor } from "@/lib/messages";
import { forgetVideo, readResumes } from "@/lib/store/resume";
import { useDebounced } from "@/lib/useDebounced";
import { AskBox } from "./AskBox";
import { ContinueSection } from "./ContinueSection";
import { FirstRun } from "./FirstRun";
import { SHOW, showGroup, type Show } from "./groups";
import { LectureList } from "./LectureList";
import { SelectionBar } from "./SelectionBar";
import { StorageNotice } from "./StorageNotice";
import { plural, tx } from "@/i18n";

export function Library() {
  const { setAddOpen } = useAddLectures();
  const [search, setSearch] = useState("");
  const q = useDebounced(search, 300);
  const [language, setLanguage] = useState("");
  const [show, setShow] = useState<Show>("all");
  const [sort, setSort] = useState<NonNullable<VideoFilters["sort"]>>("created_desc");
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [askOpen, setAskOpen] = useState(false);
  const requests = useMemo(() => createAskRequests(), []); // the hero box hands its question to the sheet's panel, once (H2)
  const [selecting, setSelecting] = useState(false);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [confirmDelete, setConfirmDelete] = useState(false);
  const lastPicked = useRef<string | null>(null);
  const navigate = useNavigate();
  const action = useVideoAction();
  const createExport = useCreateExport();
  const filters: VideoFilters = useMemo(() => ({ q: q || undefined, language: language || undefined, sort }), [q, language, sort]);
  const { data, isLoading, error, fetchNextPage, hasNextPage, isFetchingNextPage } = useVideos(filters); // M1: page by page, as the list is scrolled
  const all = useMemo(() => (data?.pages ?? []).flatMap((p) => p.items), [data]);
  const videos = useMemo(() => (show === "all" ? all : all.filter((v) => showGroup(v) === show)), [all, show]);
  const counts = useMemo(() => {
    const n: Record<Show, number> = { all: all.length, ready: 0, processing: 0, attention: 0 };
    for (const v of all) n[showGroup(v)] += 1;
    return n;
  }, [all]);
  const resumes = useMemo(() => readResumes(), [all]); // eslint-disable-line react-hooks/exhaustive-deps
  const filtering = !!(q || language || show !== "all");
  const empty = !isLoading && all.length === 0 && !q && !language;
  const anyReady = counts.ready > 0;

  const askLibrary = (text: string) => {
    const question = text.trim();
    if (!question) return;
    requests.push({ kind: "text", text: question });
    setAskOpen(true);
  };

  // Select several: a "Select" text button (touch friendly); Shift+click a checkbox also selects the range since the last one.
  const onSelect = (id: string, shift: boolean) => {
    setSelected((old) => {
      const next = new Set(old);
      if (shift && lastPicked.current) {
        const ids = videos.map((v) => v.video_id);
        const [a, b] = [ids.indexOf(lastPicked.current), ids.indexOf(id)].sort((x, y) => x - y);
        if (a >= 0 && b >= 0) { for (const each of ids.slice(a, b + 1)) next.add(each); lastPicked.current = id; return next; }
      }
      if (next.has(id)) next.delete(id); else next.add(id);
      lastPicked.current = id;
      return next;
    });
  };
  const stopSelecting = () => { setSelecting(false); setSelected(new Set()); lastPicked.current = null; };
  const picked = all.filter((v) => selected.has(v.video_id));
  const shareable = picked.filter((v) => v.status === "ready");
  // H6: say how many were deleted, and keep the ones that were not selected so the learner can try again.
  const deleteSelected = async () => {
    let ok = 0;
    const failed = new Set<string>();
    for (const v of picked) {
      try {
        await action.mutateAsync({ videoId: v.video_id, action: "delete" });
        forgetVideo(v.video_id);
        ok += 1;
      } catch (er) {
        failed.add(v.video_id);
        toast.error(messageFor(er instanceof ApiError ? er.code : null, `"${v.title}" was not deleted.`));
      }
    }
    if (ok > 0) toast.success(plural(ok, "Deleted 1 lecture", "Deleted {count} lectures"));
    setConfirmDelete(false);
    if (failed.size > 0) setSelected(failed);
    else stopSelecting();
  };
  const shareSelected = () =>
    createExport.mutate({ video_ids: shareable.map((v) => v.video_id), include_originals: false }, {
      onSuccess: () => { toast(tx("Making the share file")); stopSelecting(); navigate("/bundles"); },
      onError: (er) => toast.error(messageFor(er instanceof ApiError ? er.code : null, tx("The share file was not started."))),
    });
  const count = (id: Show) => (isLoading ? "…" : `${counts[id]}${hasNextPage ? "+" : ""}`);

  const context = (
    <div className="flex flex-col gap-12">
      <PageIntro
        display eyebrow={tx("Learn")}
        title={<>{tx("What do you want to")}{" "}<em>{tx("understand today?")}</em></>}
        lead={<>{tx("Ask in")} English, <span lang="hi">हिन्दी</span>, <span lang="ta">தமிழ்</span>{" "}{tx("or")}{" "}<span lang="ml">മലയാളം</span>{tx(". Every answer points to its moment.")}</>}
      />
      <AskBox videos={all} anyReady={anyReady} loading={isLoading} onAsk={askLibrary} onHistory={() => setAskOpen(true)} />
      {anyReady ? (
        <ul className="m-0 flex list-none flex-wrap gap-3 p-0" aria-label={tx("Questions to try")}>
          {LIBRARY_STARTERS.map((text) => <li key={text}><Chip className="h-auto min-h-9 py-2 text-left whitespace-normal" onClick={() => askLibrary(text)}>{text}</Chip></li>)}
        </ul>
      ) : null}
    </div>
  );

  return (
    <div className="page pt-8 lg:pt-16">
      <SplitLayout variant="A" context={context}>
        <div className="flex flex-col gap-16">
          <StorageNotice />
          {error ? <Notice tone="danger">{messageFor(error instanceof ApiError ? error.code : null, tx("Your lectures did not load. Reload the page."))}</Notice> : null}

          {empty ? <FirstRun onAdd={() => setAddOpen(true)} /> : (
            <>
              {!filtering ? <ContinueSection videos={all} resumes={resumes} /> : null}
              {!filtering ? <ReviewSection onPlay={(card) => navigate(`/videos/${card.video_id}?t=${Math.floor(card.citation.start)}`)} /> : null}

              <section aria-labelledby="lectures">
                <Rule strong />
                <div className="flex flex-wrap items-center gap-x-6 gap-y-3 py-6">
                  <h2 id="lectures" className="t-eyebrow">{tx("Your lectures")}</h2>
                  <div className="ms-auto flex flex-wrap items-center gap-x-6 gap-y-3">
                    <Field label={tx("Search titles")} hideLabel className="w-60">
                      <Input size="sm" type="search" placeholder={tx("Search titles")} value={search} onChange={(e) => setSearch(e.target.value)} />
                    </Field>
                    <Button variant="text" size="sm" aria-expanded={filtersOpen} aria-controls="lecture-filters" onClick={() => setFiltersOpen(!filtersOpen)}>{tx("Filters")}</Button>
                    <Button variant="text" size="sm" aria-pressed={selecting} onClick={() => (selecting ? stopSelecting() : setSelecting(true))}>{selecting ? tx("Done") : tx("Select")}</Button>
                  </div>
                </div>

                <TextTabs value={show} onValueChange={(v) => setShow(v as Show)}>
                  <TextTabsList aria-label={tx("Show")} className="flex-wrap gap-x-8">
                    {SHOW.map(({ id, label }) => <TextTab key={id} value={id} count={count(id)}>{label}</TextTab>)}
                  </TextTabsList>

                  <div id="lecture-filters" hidden={!filtersOpen} className="flex flex-wrap gap-6 border-b border-rule py-6">
                    <Field label={tx("Language")}>
                      <Select size="sm" value={language} onChange={(e) => setLanguage(e.target.value)}>
                        <option value="">{tx("Any language")}</option>
                        {(["en", "hi", "ta", "ml", "mixed"] as const).map((l) => <option key={l} value={l} lang={l === "mixed" ? "en" : l}>{languageName(l)}</option>)}
                      </Select>
                    </Field>
                    <Field label={tx("Sort")}>
                      <Select size="sm" value={sort} onChange={(e) => setSort(e.target.value as typeof sort)}>
                        <option value="created_desc">{tx("Newest first")}</option><option value="title">{tx("By title")}</option><option value="duration">{tx("Longest first")}</option>
                      </Select>
                    </Field>
                  </div>

                  <TextTabsContent value={show} className="flex-none">
                    {isLoading ? <div role="status" aria-label={tx("Loading your lectures")}>{Array.from({ length: 4 }, (_, i) => <LectureRowSkeleton key={i} />)}</div> : null}
                    {!isLoading && videos.length === 0 ? (
                      <EmptyState className="border-t-0" title={tx("No lectures match")}
                        action={<Button variant="secondary" onClick={() => { setSearch(""); setLanguage(""); setShow("all"); }}>{tx("Show all lectures")}</Button>} />
                    ) : null}
                    {videos.length > 0 ? (
                      <LectureList videos={videos} resumes={resumes} selecting={selecting} selected={selected} onSelect={onSelect}
                        onReachEnd={hasNextPage && !isFetchingNextPage ? () => void fetchNextPage() : undefined} />
                    ) : null}
                  </TextTabsContent>
                </TextTabs>

                {selecting ? (
                  <SelectionBar
                    count={selected.size} shareable={shareable.length} sharing={createExport.isPending} deleting={action.isPending}
                    onDelete={() => setConfirmDelete(true)} onStop={stopSelecting} onShare={shareSelected}
                  />
                ) : null}
              </section>
            </>
          )}
        </div>
      </SplitLayout>

      <ConfirmDialog open={confirmDelete} onOpenChange={setConfirmDelete} title={plural(picked.length, "Delete 1 lecture?", "Delete {count} lectures?")}
        description={tx("Everything for them is removed from this PC, with your notes on them.")} confirm="Delete" busy={action.isPending} onConfirm={() => void deleteSelected()}>
        <ul className="t-small m-0 max-h-48 list-disc space-y-1 overflow-auto ps-5 text-ink">{picked.map((v) => <li key={v.video_id} lang="en">{v.title}</li>)}</ul>
      </ConfirmDialog>

      <AskLibrarySheet
        open={askOpen} onOpenChange={setAskOpen} requests={requests}
        onCitation={(c) => { setAskOpen(false); navigate(`/videos/${c.video_id}?t=${Math.floor(c.start)}${c.frame_id ? `&frame=${c.frame_id}` : ""}`); }}
      />
    </div>
  );
}
