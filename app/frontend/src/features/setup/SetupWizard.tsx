import { useQuery } from "@tanstack/react-query";
import { useMemo, useState, type ReactNode } from "react";
import { Link, useNavigate } from "react-router-dom";
import { ApiError } from "@/api/client";
import { useHealth, useJobDetail, useSetupStatus, useStartModelSetup, useVideos } from "@/api/hooks";
import { keys } from "@/api/keys";
import type { SetupProgress } from "@/api/sseCache";
import type { SetupStatus } from "@/contracts/_generated";
import { AccordionList, AccordionRow, Button, Details, Field, Input, Notice, PageIntro, Progress, SplitLayout, StatusDot, type StatusTone } from "@/design";
import { STATUS_HINTS } from "@/features/activity";
import { useAddLectures } from "@/features/uploads";
import { formatBytes } from "@/lib/format";
import { dismissSetup } from "./dismissed";
import { N, getLocale, plural, translated, tx } from "@/i18n";

const TERMS_URL = "https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual";
const STEPS = translated([N("Check this PC"), N("Download the models"), N("Try a test video"), N("Done")]);
/** Registry facts (runbook section 4) that SetupStatus does not carry: the optional deep-mode model is not part of
 * the download, and the language-ID key uses the same files as the Whisper ASR key. */
const OPTIONAL_MODELS = new Set(["vlm.qwen3.6-35b-a3b"]);
const SHARED_FILES: Record<string, string> = { "lid.whisper-large-v3": "asr.whisper-large-v3" };

const CHECK_TONE: Record<"ok" | "warn" | "fail", { tone: StatusTone; text: string }> = {
  ok: { tone: "done", get text() { return tx("OK"); } }, warn: { tone: "attention", get text() { return tx("Warning"); } }, fail: { tone: "failed", get text() { return tx("Failed"); } },
};

/** The hairline rows inside a step. */
function Rows({ label, children }: { label: string; children: ReactNode }) {
  return <ul className="m-0 list-none border-t border-rule p-0" aria-label={label}>{children}</ul>;
}

function ChecksStep({ status }: { status: SetupStatus }) {
  const system = status.checks.filter((c) => !c.check.startsWith("Model "));
  return (
    <Rows label={tx("Checks")}>
      {system.map((c) => (
        <li key={c.check} className="flex flex-col gap-2 border-b border-rule py-4">
          <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-1">
            <p className="t-body min-w-0 text-ink"><span className="font-medium">{c.check}</span>{c.detail ? <span className="text-body"> · {c.detail}</span> : null}</p>
            <StatusDot tone={CHECK_TONE[c.status].tone}>{CHECK_TONE[c.status].text}</StatusDot>
          </div>
          {c.fix && c.status !== "ok" ? <p className="t-small">{tx("Fix: {fix}", { fix: c.fix })}</p> : null}
        </li>
      ))}
    </Rows>
  );
}

function ModelsStep({ status, jobId, onJob }: { status: SetupStatus; jobId: string | null; onJob: (id: string) => void }) {
  const [token, setToken] = useState("");
  const start = useStartModelSetup();
  const job = useJobDetail(jobId, !!jobId);
  const progress = useQuery<SetupProgress | null>({ queryKey: keys.setupProgress(jobId ?? ""), queryFn: () => null, enabled: false, initialData: null });
  const running = !!jobId && (job.data?.job.status ?? "running") === "running";
  const failed = job.data?.job.status === "failed" ? job.data.job : null;
  const missing = status.models.filter((m) => !m.present && !OPTIONAL_MODELS.has(m.model_key));
  const download = () => start.mutate({ hf_token: token.trim() || null }, {
    onSuccess: (j) => { setToken(""); onJob(j.job_id); },  // the field is cleared: the token is used once
  });
  return (
    <div className="flex flex-col gap-6">
      <Rows label={tx("Models")}>
        {status.models.map((m) => {
          const live = progress.data?.models[m.model_key];
          const downloading = running && live?.phase === "downloading";
          const done = m.present || live?.phase === "done";
          return (
            <li key={m.model_key} className="flex flex-col gap-2 border-b border-rule py-4">
              <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-1">
                <p className="t-body min-w-0 truncate text-ink" lang="en">{m.model_key}</p>
                <StatusDot tone={done ? "done" : downloading ? "working" : "waiting"}>
                  {done ? tx("Downloaded") : downloading ? (live?.total_bytes ? <span className="tabular">{formatBytes(live.done_bytes ?? 0)} / {formatBytes(live.total_bytes)}</span> : tx("Starting…")) : tx("Not downloaded")}
                </StatusDot>
              </div>
              <p className="t-small tabular">
                {SHARED_FILES[m.model_key] ? `same files as ${SHARED_FILES[m.model_key]}` : m.size_bytes ? formatBytes(m.size_bytes) : ""}
                {OPTIONAL_MODELS.has(m.model_key) && !m.present ? " · optional (deep mode), not downloaded" : ""}
              </p>
              {m.gated && !m.present ? (
                <Button asChild variant="text" size="sm" className="self-start">
                  <a href={TERMS_URL} target="_blank" rel="noreferrer noopener">{tx("Accept the model terms first")}</a>
                </Button>
              ) : null}
            </li>
          );
        })}
      </Rows>
      {running && progress.data ? <Progress value={progress.data.total ? progress.data.done / progress.data.total : 0} label={tx("Models done")} /> : null}
      {running && !progress.data ? <p className="t-small" role="status">{tx("Starting…")}</p> : null}
      {failed ? <Notice tone="danger">{failed.error?.message ?? tx("The download failed.")}</Notice> : null}
      {start.error ? <Notice tone="danger">{start.error instanceof ApiError ? start.error.message : tx("Could not start the download.")}</Notice> : null}
      {missing.length ? (
        <div className="flex flex-wrap items-end gap-6">
          <Field label={tx("Hugging Face read token")} hint={tx("Used once, never saved.")}>
            <Input type="password" autoComplete="off" spellCheck={false} maxLength={200} className="w-80 max-w-full" value={token} onChange={(e) => setToken(e.target.value)} disabled={running} />
          </Field>
          <Button variant="secondary" busy={running || start.isPending} onClick={download}>{running ? tx("Downloading") : tx("Download")}</Button>
        </div>
      ) : null}
    </div>
  );
}

function TestVideoStep() {
  const { setAddOpen } = useAddLectures();
  const { data } = useVideos({ sort: "created_desc" });
  const latest = data?.pages[0]?.items[0];
  const tone: StatusTone = latest?.status === "ready" ? "done" : latest?.status === "failed" ? "failed" : "working";
  return (
    <div className="flex flex-col items-start gap-6">
      <Button variant="secondary" onClick={() => setAddOpen(true)}>{tx("Add a test video")}</Button>
      {latest ? (
        <div className="flex w-full flex-wrap items-center gap-x-6 gap-y-2 border-y border-rule py-4">
          <p className="t-body min-w-0 flex-1 truncate text-ink">{latest.title}</p>
          <StatusDot tone={tone}>{latest.status === "ready" ? tx("Ready") : STATUS_HINTS[latest.status]}</StatusDot>
          {latest.status === "ready" ? <Button size="sm" variant="secondary" asChild><Link to={`/videos/${latest.video_id}?t=30`}>{tx("Ask “What is explained here?”")}</Link></Button> : null}
        </div>
      ) : <p className="t-body">{tx("No video yet.")}</p>}
    </div>
  );
}

function DoneStep() {
  const { data } = useHealth();
  const guard = data?.offline_guard;
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
        <span className="t-body text-ink">{tx("Offline guard")}</span>
        <StatusDot tone={guard?.enabled ? "done" : "attention"}>{guard?.enabled ? tx("On") : tx("Off")}</StatusDot>
        {guard?.last_self_test_at ? <span className="t-small">{tx("self-test passed {date}", { date: new Date(guard.last_self_test_at).toLocaleString(getLocale()) })}</span> : <span className="t-small text-danger">{tx("self-test not passed")}</span>}
      </div>
      <p className="t-small">{tx("You can run this setup again from Settings → System.")}</p>
    </div>
  );
}

/**
 * The first-run wizard (FIRST_RUN_AND_OPERATIONS "First-run wizard"; AUDIT_AND_UI_BLUEPRINT 6.8): four numbered steps, only
 * the current one open. Finished steps show a done dot.
 */
export function SetupWizard() {
  const navigate = useNavigate();
  const status = useSetupStatus();
  const [step, setStep] = useState(0);
  const [done, setDone] = useState<Set<number>>(new Set());
  const [jobId, setJobId] = useState<string | null>(null);
  const s = status.data;
  const failedCount = useMemo(() => (s?.checks ?? []).filter((c) => !c.check.startsWith("Model ") && c.status === "fail").length, [s]);
  const finish = () => { dismissSetup(); navigate("/"); };
  const next = (to: number) => { setDone((old) => new Set(old).add(step)); setStep(to); };

  const page = (children: ReactNode) => <div className="page pt-8 lg:pt-16">{children}</div>;
  const title = <>{tx("Four steps,")}{" "}<em>{tx("then you can learn.")}</em></>;
  if (status.isLoading) {
    return page(<div className="flex max-w-[44ch] flex-col gap-6"><PageIntro display eyebrow={tx("Set up")} title={title} /><p className="t-small" role="status">{tx("Running the checks…")}</p></div>);
  }
  if (!s) {
    const code = status.error instanceof ApiError ? status.error.code : null;
    return page(
      <div className="flex max-w-[60ch] flex-col gap-6">
        <PageIntro display eyebrow={tx("Set up")} title={title} />
        <Notice tone="danger" action={<Button variant="text" size="sm" onClick={() => void status.refetch()}>{tx("Try again")}</Button>}>{tx("Could not load the setup status.")}</Notice>
        <Details code={code}>{status.error?.message}</Details>
      </div>,
    );
  }

  const missing = s.models.filter((m) => !m.present && !OPTIONAL_MODELS.has(m.model_key));
  const total = missing.filter((m) => !SHARED_FILES[m.model_key]).reduce((sum, m) => sum + (m.size_bytes ?? 0), 0);
  const leads = [
    failedCount ? plural(failedCount, "1 check failed. Fix it, then check again.", "{count} checks failed. Fix them, then check again.") : tx("Everything WeLe needs on this PC is in place."),
    missing.length ? tx("Models to download (≈ {size})", { size: formatBytes(total) }) : tx("Every model is downloaded."),
    tx("Add a short video (a few minutes is enough) and watch it go through the steps. When it is Ready, ask a question at 00:30."),
    tx("WeLe is ready. Everything stays on this PC."),
  ];
  const recheck = <Button variant="text" onClick={() => void status.refetch()} disabled={status.isFetching}>{status.isFetching ? tx("Checking…") : tx("Check again")}</Button>;
  const later = <Button variant="text" onClick={finish}>{tx("Do this later")}</Button>;
  const continueFrom = (to: number, disabled?: boolean, reason?: string) => (
    <div className="mt-8 flex flex-wrap items-center gap-x-6 gap-y-3">
      <Button onClick={() => next(to)} disabled={disabled}>{tx("Continue")}</Button>
      {disabled && reason ? <span className="t-small">{reason}</span> : null}
      {step < 2 ? recheck : null}
      {later}
    </div>
  );
  const bodies: ReactNode[] = [
    <>{<ChecksStep status={s} />}{continueFrom(1, failedCount > 0, tx("Continue is available when every check passes."))}</>,
    <><ModelsStep status={s} jobId={jobId} onJob={setJobId} />{continueFrom(2, !s.setup_complete, tx("Continue is available when the required models are downloaded."))}</>,
    <><TestVideoStep />{continueFrom(3)}</>,
    <><DoneStep /><div className="mt-8"><Button onClick={finish}>{tx("Go to the library")}</Button></div></>,
  ];
  const context = <PageIntro display eyebrow={tx("Set up · Step {n} of {total}", { n: step + 1, total: STEPS.length })} title={title} lead={leads[step]} />;
  return page(
    <SplitLayout variant="A" context={context}>
      <AccordionList ordered className="border-t-[1.5px]">
        {STEPS.map((name, i) => (
          <AccordionRow
            key={name} label={name} title={name} headingLevel={2}
            lead={done.has(i) ? <span className="block w-8"><StatusDot tone="done"><span className="sr-only">{tx("Done")}</span></StatusDot></span> : <span className="t-small tabular block w-8">{String(i + 1).padStart(2, "0")}</span>}
            leadWidth={32}
            open={step === i} onOpenChange={(open) => { if (open) setStep(i); }}
            body={bodies[i]} lazy
          />
        ))}
      </AccordionList>
    </SplitLayout>,
  );
}
