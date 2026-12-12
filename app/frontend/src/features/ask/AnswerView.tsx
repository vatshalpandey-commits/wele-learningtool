import { Fragment, useState, type ReactNode } from "react";
import { toast } from "sonner";
import { Button, Chip } from "@/design";
import type { Answer, AnswerSentence, SingleLanguage } from "@/contracts/_generated";
import { CitationChip, type CitationHandlers } from "./CitationChip";
import { Evidence } from "./Evidence";
import { tx } from "@/i18n";

export type { CitationHandlers };

/** What a student can do with an answer (ADR-0018 "Questions and answers"). Each is shown only when it is wired. */
export interface AnswerActions {
  onFollowUp?: (kind: FollowUp, answer: Answer) => void;
  onAddToNotes?: (answer: Answer) => void;
  onQuizMe?: (answer: Answer) => void;
}

export type FollowUp = "simpler" | "example" | "elsewhere";

export const FOLLOW_UPS: { kind: FollowUp; label: string }[] = [
  { kind: "simpler", get label() { return tx("Explain more simply"); } },
  { kind: "example", get label() { return tx("Give an example"); } },
  { kind: "elsewhere", get label() { return tx("Where else is this covered?"); } },
];

/** The words of a follow-up question, about the question that was asked. */
export function followUpQuestion(kind: FollowUp, asked: string): string {
  const about = asked.trim().replace(/[?.!।]+$/, "");
  if (kind === "simpler") return `Explain this more simply, for someone new to the topic: ${about}`;
  if (kind === "example") return `Give an example from the lecture for: ${about}`;
  return `Which of my lectures also cover this, and where: ${about}?`;
}


function SentenceBody({ sentence, language, english, library, handlers }: {
  sentence: AnswerSentence; language: SingleLanguage; english: boolean; library: boolean; handlers: CitationHandlers;
}) {
  const text = english && sentence.text_en ? sentence.text_en : sentence.text;
  const lang = english && sentence.text_en ? "en" : language;
  return (
    <>
      <span lang={lang}>{text}</span>{" "}
      {sentence.citations.map((c) => <CitationChip key={c.key} citation={c} showTitle={library} {...handlers} />)}
    </>
  );
}

/** Consecutive items become one bulleted list and consecutive steps one numbered list (ADR-0020). */
export function groupSentences(sentences: AnswerSentence[]): { form: "text" | "item" | "step"; sentences: AnswerSentence[] }[] {
  const groups: { form: "text" | "item" | "step"; sentences: AnswerSentence[] }[] = [];
  for (const s of sentences) {
    const form = s.form ?? "text";
    const last = groups[groups.length - 1];
    if (last && last.form === form && form !== "text") last.sentences.push(s);
    else groups.push({ form, sentences: [s] });
  }
  return groups;
}

function Sentences({ sentences, language, english, draft, library, handlers }: {
  sentences: AnswerSentence[]; language: SingleLanguage; english: boolean; draft?: boolean; library: boolean; handlers: CitationHandlers;
}) {
  return (
    <div className={draft ? "t-body flex max-w-[60ch] flex-col gap-2" : "t-body flex max-w-[60ch] flex-col gap-2 text-ink"} data-draft={draft || undefined}>
      {groupSentences(sentences).map((group, g) => {
        const items = group.sentences.map((s, i) => <SentenceBody key={i} sentence={s} language={language} english={english} library={library} handlers={handlers} />);
        if (group.form === "step") return <ol key={g} className="list-decimal space-y-1.5 ps-6" data-form="step">{items.map((x, i) => <li key={i}>{x}</li>)}</ol>;
        if (group.form === "item") return <ul key={g} className="list-disc space-y-1.5 ps-6" data-form="item">{items.map((x, i) => <li key={i}>{x}</li>)}</ul>;
        return <Fragment key={g}>{items.map((x, i) => <p key={i}>{x}</p>)}</Fragment>;
      })}
    </div>
  );
}

const NOT_COVERED: Record<SingleLanguage, { video: string; library: string; closest: string }> = {
  en: { video: "The lecture does not cover this.", library: "Your lectures do not cover this.", closest: "The closest moments:" },
  hi: { video: "यह लेक्चर इस बारे में नहीं बताता।", library: "आपके लेक्चर इस बारे में नहीं बताते।", closest: "सबसे नज़दीकी पल:" },
  ta: { video: "இந்த விரிவுரை இதைப் பற்றிப் பேசவில்லை.", library: "உங்கள் விரிவுரைகள் இதைப் பற்றிப் பேசவில்லை.", closest: "மிக அருகிலுள்ள தருணங்கள்:" },
  ml: { video: "ഈ പ്രഭാഷണം ഇതിനെക്കുറിച്ച് പറയുന്നില്ല.", library: "നിങ്ങളുടെ പ്രഭാഷണങ്ങൾ ഇതിനെക്കുറിച്ച് പറയുന്നില്ല.", closest: "ഏറ്റവും അടുത്ത നിമിഷങ്ങൾ:" },
};


/** One answer: the final one (`answer`) or the sentences streamed so far (`draft`, shown muted until `qa_completed`). */
export function AnswerView({ answer, draftSentences, handlers, library, language, actions, footer }: {
  answer?: Answer | null; draftSentences?: (AnswerSentence | undefined)[]; handlers: CitationHandlers; library?: boolean; language?: SingleLanguage;
  actions?: AnswerActions; footer?: ReactNode;
}) {
  const [english, setEnglish] = useState(false);
  if (!answer) {
    const sentences = (draftSentences ?? []).filter((s): s is AnswerSentence => !!s);
    if (sentences.length === 0) return null;
    return (
      <div aria-live="polite" data-testid="answer-draft" className="flex flex-col gap-2">
        <p className="t-eyebrow">{tx("Still writing")}</p>
        <Sentences sentences={sentences} language={language ?? "en"} english={false} draft library={!!library} handlers={handlers} />
        {footer}
      </div>
    );
  }
  const text = answer.sentences.map((s) => (english && s.text_en ? s.text_en : s.text)).join(" ");
  const words = NOT_COVERED[answer.language] ?? NOT_COVERED.en;
  return (
    <div className="flex flex-col gap-4" data-testid="answer-final">{/* M11: not a live region; TurnItem says "Answer ready" once */}
      {answer.insufficient_evidence ? (
        <>
          <p lang={answer.language}>{library ? words.library : words.video}</p>
          {answer.suggestions.length ? (
            <p className="t-small flex flex-wrap items-center gap-2">
              <span lang={answer.language}>{words.closest}</span>{answer.suggestions.map((c) => <CitationChip key={c.key} citation={c} showTitle={library} {...handlers} />)}
            </p>
          ) : null}
        </>
      ) : (
        <Sentences sentences={answer.sentences} language={answer.language} english={english} library={!!library} handlers={handlers} />
      )}
      {!answer.insufficient_evidence ? <Evidence answer={answer} library={!!library} handlers={handlers} /> : null}
      <div className="flex flex-wrap items-center gap-6">
        <Button
          variant="text" size="sm" aria-label={tx("Copy the answer")}
          onClick={() => { void navigator.clipboard?.writeText(text).then(() => toast.success(tx("Copied")), () => toast.error(tx("Could not copy"))); }}
        >
          {tx("Copy")}
        </Button>
        {actions?.onAddToNotes && !answer.insufficient_evidence ? (
          <Button variant="text" size="sm" onClick={() => actions.onAddToNotes?.(answer)}>{tx("Add to my notes")}</Button>
        ) : null}
        {answer.translated ? (
          <Button variant="text" size="sm" onClick={() => setEnglish(!english)} aria-pressed={english}>
            {english ? tx("Show the translation") : tx("Show the English")}
          </Button>
        ) : answer.language !== "en" ? (
          <span className="t-small">{tx("Shown in English: the translation did not work for this answer.")}</span>
        ) : null}
      </div>
      {(actions?.onFollowUp || actions?.onQuizMe) && !answer.insufficient_evidence ? (
        <ul className="flex flex-wrap gap-2" aria-label={tx("Follow-up questions")} data-testid="follow-ups">
          {actions.onFollowUp ? FOLLOW_UPS.map((f) => (
            <li key={f.kind}><Chip onClick={() => actions.onFollowUp?.(f.kind, answer)}>{f.label}</Chip></li>
          )) : null}
          {actions.onQuizMe ? <li><Chip onClick={() => actions.onQuizMe?.(answer)}>{tx("Quiz me on this")}</Chip></li> : null}
        </ul>
      ) : null}
      {footer}
    </div>
  );
}

