import { useRef } from "react";
import { useQuery } from "@tanstack/react-query";
import { Loader2 } from "lucide-react";
import { toast } from "sonner";
import { useCancelTurn, useTurn } from "@/api/hooks";
import { keys } from "@/api/keys";
import type { Draft } from "@/api/sseCache";
import { AnswerView, type AnswerActions, type CitationHandlers } from "./AnswerView";
import { messageFor } from "@/lib/messages";
import { Button, Details, Notice } from "@/design";
import type { QaTurn } from "@/contracts/_generated";
import { LANGUAGE_NAMES, langAttr } from "@/lib/format";
import { N, tx } from "@/i18n";


const STATUS_TEXT: Record<string, string> = {
  queued: N("Waiting for its turn"), retrieving: N("Finding the moments that answer it"), answering: N("Writing the answer"), translating: N("Translating the answer"),
};

export function statusLine(status: string, detail: string): string {
  if (status === "waiting_gpu") {
    const busy = detail.startsWith("processing ") ? detail.slice("processing ".length) : "";
    return busy ? tx("Waiting for the graphics card, which is busy with {busy}", { busy }) : tx("Waiting for the graphics card");
  }
  return STATUS_TEXT[status] ? tx(STATUS_TEXT[status]) : tx("Working on it");
}

/** One sentence: what happened and what to do. The code goes in Details (specs/ux/VOICE.md). */
export function errorText(turn: QaTurn): string {
  const error = turn.error;
  if (!error) return tx("The question did not get an answer. Ask again.");
  if (error.code === "E_CANCELLED") return tx("You stopped this answer.");
  if (error.code === "E_LEASE_TIMEOUT") {
    const holder = (error.details as { holder_title?: string } | undefined)?.holder_title;
    return holder ? tx("The graphics card is busy with {holder}. Ask again in a few minutes.", { holder }) : messageFor("E_LEASE_TIMEOUT");
  }
  // A question about a time outside the lecture explains itself ("The video is only 12 minutes long").
  if (error.code === "E_VALIDATION" && error.message) return error.message;
  return messageFor(error.code, error.message);
}

export function TurnItem({ turnId, initial, handlers, library, onRetry, actions }: {
  turnId: string; initial?: QaTurn; handlers: CitationHandlers; library: boolean; onRetry: (turn: QaTurn) => void;
  actions?: (turn: QaTurn) => AnswerActions;
}) {
  const turn = useTurn(turnId);
  const cancel = useCancelTurn();
  const draft = useQuery<Draft | undefined>({ queryKey: keys.draft(turnId), queryFn: () => undefined, enabled: false });
  // M11: "Answer ready" is said once, for an answer that finishes during this visit; answers already in the history are silent.
  const finishedBefore = useRef((turn.data ?? initial)?.status === "completed");
  const data = turn.data ?? initial;
  if (!data) return null;
  const done = data.status === "completed";
  const failed = data.status === "failed";
  const language = data.question_language ?? "en";
  return (
    <li className="flex flex-col gap-4 border-t border-rule pt-8 first:border-t-0 first:pt-0" data-testid="turn" data-status={data.status}>
      {done && !finishedBefore.current ? <p className="sr-only" role="status">{tx("Answer ready")}</p> : null}
      <div className="flex flex-col gap-2">
        <p className="t-eyebrow">{tx("You")} · {LANGUAGE_NAMES[language]}{data.question_mode === "voice" ? ` · ${tx("voice")}` : ""}{data.deep_mode ? ` · ${tx("deep")}` : ""}</p>
        <p lang={language} className="t-row whitespace-pre-wrap">{data.question_text}</p>
        {data.question_normalized ? (
          <p className="t-small">
            {tx("Understood as:")}{" "}<span lang={langAttr(data.question_language)} className="text-ink">{data.question_normalized}</span>
          </p>
        ) : null}
      </div>
      <div className="flex flex-col gap-4">
        {!done && !failed ? (
          <>
            <div className="flex items-center gap-6">
              <p className="t-small flex items-center gap-2" role="status" aria-live="polite">
                <Loader2 className="size-4 motion-safe:animate-spin" aria-hidden /> {statusLine(draft.data?.status ?? data.status, draft.data?.detail ?? "")}
              </p>
              <Button variant="text" size="sm" className="ml-auto" disabled={cancel.isPending} data-testid="stop-answer"
                onClick={() => cancel.mutate(data.turn_id, { onError: () => toast.error(tx("The answer had already finished")) })}>
                {tx("Stop")}
              </Button>
            </div>
            <AnswerView draftSentences={draft.data?.sentences} handlers={handlers} library={library} language={data.question_language ?? "en"} />
          </>
        ) : null}
        {done ? <AnswerView answer={data.answer} handlers={handlers} library={library} actions={actions?.(data)} /> : null}
        {failed ? (
          <div className="flex flex-col gap-4">
            {data.error?.code === "E_CANCELLED" ? (
              <AnswerView draftSentences={draft.data?.sentences} handlers={handlers} library={library} language={data.question_language ?? "en"} />
            ) : null}
            <Notice tone={data.error?.code === "E_CANCELLED" ? "ink" : "danger"} action={<Button variant="text" size="sm" onClick={() => onRetry(data)}>{tx("Ask again")}</Button>}>
              <p>{errorText(data)}</p>
              {data.error?.code !== "E_CANCELLED" ? <Details code={data.error?.code}>{data.error?.message}</Details> : null}
            </Notice>
          </div>
        ) : null}
        {done && data.latency_ms != null ? <p className="t-small tabular">{(data.latency_ms / 1000).toFixed(1)} s</p> : null}
      </div>
    </li>
  );
}
