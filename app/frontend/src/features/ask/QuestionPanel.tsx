import { forwardRef, useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { ApiError } from "@/api/client";
import { transcribeVoice, useAskQuestion, useSettings, useTurns } from "@/api/hooks";
import { followUpQuestion, type AnswerActions, type CitationHandlers, type FollowUp } from "./AnswerView";
import { Chip } from "@/design";
import { messageFor } from "@/lib/messages";
import { useRecorder } from "./useRecorder";
import { AskOptions } from "./AskOptions";
import { Composer, type Heard } from "./Composer";
import { LIBRARY_PANEL_STARTERS, VIDEO_STARTERS } from "./starters";
import { TurnItem } from "./TurnItem";
import type { AskRequest, AskRequests } from "./requests";
import type { Answer, QaTurn, QaTurnCreate, SingleLanguage } from "@/contracts/_generated";
import { readPref, writePref, type LanguagePin } from "@/lib/prefs";
import { tx } from "@/i18n";

export const AUTO_SEND_MIN_PROBABILITY = 0.6; // WF-03 section 7 (ADR-0013)
export interface QuestionPanelHandle {
  focus: () => void;
  toggleRecording: () => void;
}

interface Props {
  /** The open video. Without one the panel asks the whole library (the library page's sheet). */
  videoId?: string;
  /** Why asking is not possible (the video is not Ready), shown instead of the box. */
  disabledReason?: string | null;
  getTime?: () => number;
  handlers: CitationHandlers;
  lockedToLibrary?: boolean;
  /** Questions handed over from elsewhere on the screen (H2): each is taken from the queue and asked once. */
  requests?: AskRequests;
  /** "Add to my notes" on an answer (ADR-0018). */
  onAddToNotes?: (answer: Answer, turn: QaTurn) => void;
  /** "Quiz me" and "Quiz me on this" (ADR-0019): a quiz about the lecture, or about the moment an answer cites. */
  onQuizMe?: (aroundS: number | null) => void;
}

export const QuestionPanel = forwardRef<QuestionPanelHandle, Props>(function QuestionPanel(
  { videoId, disabledReason, getTime, handlers, lockedToLibrary, requests, onAddToNotes, onQuizMe }, ref,
) {
  const settings = useSettings();
  const ask = useAskQuestion();
  const [scope, setScope] = useState<"video" | "library">(videoId && !lockedToLibrary ? "video" : "library");
  const [pin, setPin] = useState<LanguagePin>(() => readPref<LanguagePin>("language_pin", "auto"));
  const [deep, setDeep] = useState(false);
  const [text, setText] = useState("");
  const [mode, setMode] = useState<"typed" | "voice">("typed");
  const [sessionTurns, setSessionTurns] = useState<string[]>([]);
  const [heard, setHeard] = useState<Heard | null>(null);
  const [transcribing, setTranscribing] = useState(false);
  const clip = useRef<Blob | null>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  const listEnd = useRef<HTMLDivElement>(null);
  const activeScope = lockedToLibrary || !videoId ? "library" : scope;
  const history = useTurns(activeScope, activeScope === "video" ? videoId : undefined);
  const blocked = !!disabledReason;

  // A question is on its way. The mutation reports isPending only after it starts (an await later), so a second Enter
  // in the same tick would still see false: this ref is set at once (H3).
  const sending = useRef(false);
  const send = useCallback((body: Omit<QaTurnCreate, "scope" | "video_id" | "question_mode"> & { mode?: "typed" | "voice"; scope?: "video" | "library" }) => {
    const { mode: askMode, scope: wanted, ...rest } = body;
    const use = wanted ?? activeScope;
    const create: QaTurnCreate = {
      ...rest, scope: use, video_id: use === "video" ? videoId ?? null : null, question_mode: askMode ?? "typed",
    };
    sending.current = true;
    ask.mutate(create, {
      onSettled: () => { sending.current = false; },
      onSuccess: (turn) => {
        setSessionTurns((turns) => [...turns, turn.turn_id]);
        setText("");
        setHeard(null);
        clip.current = null;
        setMode("typed");
      },
      onError: (error) => toast.error(error instanceof ApiError ? messageFor(error.code, error.message) : tx("The question could not be sent. Try again.")),
    });
  }, [activeScope, ask, videoId]);

  /** Follow-ups, notes and quiz for one finished answer (ADR-0018, ADR-0019). */
  const actionsFor = useCallback((turn: QaTurn): AnswerActions => ({
    onFollowUp: (kind: FollowUp) => send({
      question_text: followUpQuestion(kind, turn.question_text), deep_mode: deep, language_pin: pin === "auto" ? null : pin,
      scope: kind === "elsewhere" ? "library" : turn.scope,
    }),
    onAddToNotes: onAddToNotes ? (answer: Answer) => onAddToNotes(answer, turn) : undefined,
    onQuizMe: onQuizMe && turn.scope === "video" ? (answer: Answer) => onQuizMe(answer.sentences[0]?.citations[0]?.start ?? null) : undefined,
  }), [deep, onAddToNotes, onQuizMe, pin, send]);

  const submit = useCallback(() => {
    if (ask.isPending || sending.current) return; // H3: Enter while a question is on its way does nothing, as the disabled Send button
    const question = text.trim();
    if (!question || blocked) return;
    send({
      question_text: question, mode, deep_mode: deep, language_pin: pin === "auto" ? null : pin,
      playback_time_s: activeScope === "video" && getTime ? Math.round(getTime() * 10) / 10 : null,
    });
  }, [activeScope, ask.isPending, blocked, deep, getTime, mode, pin, send, text]);

  // Questions handed over (H2): drained on mount and whenever one is pushed. `take` removes it, so a remount asks nothing.
  const askRequest = (request: AskRequest) => {
    const language_pin = pin === "auto" ? null : pin;
    if (request.kind === "look") { // "Look closer": a follow-up with the frame image attached (WF-04 section 5)
      send({ question_text: "Look closer at this slide and describe what it shows in detail.", look_closer_frame_id: request.frameId, language_pin, playback_time_s: request.atS });
    } else {
      send({ question_text: request.text, deep_mode: deep, language_pin, playback_time_s: request.atS ?? null });
    }
  };
  const askRequestRef = useRef(askRequest);
  askRequestRef.current = askRequest;
  useEffect(() => {
    if (!requests) return;
    const drain = () => { for (let next = requests.take(); next; next = requests.take()) askRequestRef.current(next); };
    drain();
    return requests.subscribe(drain);
  }, [requests]);

  const retry = useCallback((turn: QaTurn) => {
    // H3: asked again about what it was asked about. QaTurn carries no playback time, so none is sent.
    send({ question_text: turn.question_text, mode: turn.question_mode, deep_mode: turn.deep_mode, language_pin: pin === "auto" ? null : pin, scope: turn.scope, playback_time_s: null });
  }, [pin, send]);

  const hear = useCallback(async (blob: Blob, forced: SingleLanguage | null) => {
    setTranscribing(true);
    try {
      const { result, probability } = await transcribeVoice(blob, forced ?? (pin === "auto" ? null : pin));
      setText(result.text);
      setMode("voice");
      setHeard({ language: result.language, probability });
      // Auto-send skips the confirm step, except when the language was only guessed with probability < 0.6 (WF-03 section 7)
      if (settings.data?.voice_auto_send && (probability === null || probability >= AUTO_SEND_MIN_PROBABILITY)) {
        send({
          question_text: result.text, mode: "voice", deep_mode: deep, language_pin: forced ?? (pin === "auto" ? null : pin),
          playback_time_s: activeScope === "video" && getTime ? Math.round(getTime() * 10) / 10 : null,
        });
      } else {
        input.current?.focus();
      }
    } catch (error) {
      toast.error(error instanceof ApiError ? messageFor(error.code, error.message) : tx("Your voice question could not be written down. Try again."));
    } finally {
      setTranscribing(false);
    }
  }, [activeScope, deep, getTime, pin, send, settings.data?.voice_auto_send]);

  const recorder = useRecorder((blob) => { clip.current = blob; void hear(blob, null); });

  useImperativeHandle(ref, () => ({
    focus: () => input.current?.focus(),
    toggleRecording: () => { if (recorder.state === "recording") recorder.stop(); else if (!blocked) void recorder.start(); },
  }), [recorder, blocked]);

  // The newest turn comes into view inside the list only: scrollIntoView would also scroll the page (ADR-0031).
  useEffect(() => {
    const list = listEnd.current?.parentElement;
    if (list) list.scrollTop = list.scrollHeight;
  }, [sessionTurns.length]);

  const past = useMemo(
    () => [...(history.data?.items ?? [])].reverse().filter((t) => !sessionTurns.includes(t.turn_id)),
    [history.data, sessionTurns],
  );
  const library = activeScope === "library";
  const starters = library ? LIBRARY_PANEL_STARTERS : VIDEO_STARTERS;
  const askStarter = (starter: { label: string; question: string; atNow?: boolean }) => {
    if (blocked || ask.isPending) return;
    if (starter.label === tx("Quiz me") && onQuizMe) { onQuizMe(null); return; } // real quiz cards (ADR-0019)
    send({
      question_text: starter.question, deep_mode: deep, language_pin: pin === "auto" ? null : pin,
      playback_time_s: starter.atNow && activeScope === "video" && getTime ? Math.round(getTime() * 10) / 10 : null,
    });
  };

  return (
    <section aria-label={tx("Ask a question")} className="flex h-full min-h-0 flex-col">
      <div className="scroll-thin min-h-0 flex-1 overflow-y-auto pb-8 pe-2" aria-label={tx("Questions and answers")}>
        {past.length === 0 && sessionTurns.length === 0 ? (
          <div className="flex flex-col gap-4">
            <p className="t-body">
              {library ? tx("Ask about all your lectures at once.") : tx("Ask about this lecture in English, हिन्दी, தமிழ் or മലയാളം.")}
            </p>
            {!blocked ? (
              <ul className="flex flex-wrap gap-2" aria-label={tx("Questions to start with")}>
                {starters.map((s) => (
                  <li key={s.label}><Chip data-testid="starter" disabled={ask.isPending} onClick={() => askStarter(s)}>{s.label}</Chip></li>
                ))}
              </ul>
            ) : null}
          </div>
        ) : null}
        <ul className="flex flex-col gap-8">
          {past.map((t) => <TurnItem key={t.turn_id} turnId={t.turn_id} initial={t} handlers={handlers} library={t.scope === "library"} onRetry={retry} actions={actionsFor} />)}
          {sessionTurns.map((id) => <TurnItem key={id} turnId={id} handlers={handlers} library={library} onRetry={retry} actions={actionsFor} />)}
        </ul>
        <div ref={listEnd} />
      </div>

      <Composer
        inputRef={input} text={text} onText={(value) => { setText(value); if (mode === "voice") setMode("typed"); }} onSubmit={submit}
        sending={ask.isPending} blocked={blocked} disabledReason={disabledReason} library={library}
        heard={heard} transcribing={transcribing} onHeardLanguage={(l) => { if (clip.current) void hear(clip.current, l); }} recorder={recorder}
      >
        <AskOptions
          showScope={!!videoId && !lockedToLibrary} scope={scope} defaultScope={videoId && !lockedToLibrary ? "video" : "library"} onScope={setScope}
          deep={deep} onDeep={setDeep} pin={pin} onPin={(value) => { setPin(value); writePref("language_pin", value); }}
        />
      </Composer>
    </section>
  );
});
