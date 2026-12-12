import { useRef, type ReactNode, type Ref } from "react";
import type { SingleLanguage } from "@/contracts/_generated";
import { IconButton, Select, Textarea } from "@/design";
import { LANGUAGE_NAMES, SINGLE_LANGUAGES } from "@/lib/format";
import type { useRecorder } from "./useRecorder";
import { tx } from "@/i18n";

export interface Heard {
  language: SingleLanguage;
  probability: number | null;
}

/**
 * The question box (AUDIT_AND_UI_BLUEPRINT 5.6.11): a 1.5 px ink rule above, the microphone at the left of the text, Send
 * at the right (filled when there is text). The text grows from 2 to 6 lines. Recording turns the microphone into a stop
 * button in the danger colour, with the seconds left. `children` go under the box (the Options button, M13).
 */
export function Composer({
  inputRef, text, onText, onSubmit, sending, blocked, disabledReason, library, heard, transcribing, onHeardLanguage, recorder, children,
}: {
  inputRef: Ref<HTMLTextAreaElement>;
  text: string;
  onText: (text: string) => void;
  onSubmit: () => void;
  /** A question is on its way: Send is disabled and Enter does nothing (H3). */
  sending: boolean;
  blocked: boolean;
  disabledReason?: string | null;
  library: boolean;
  /** The language a voice question was heard in; changing it writes the clip down again in that language. */
  heard: Heard | null;
  transcribing: boolean;
  onHeardLanguage: (language: SingleLanguage) => void;
  recorder: ReturnType<typeof useRecorder>;
  children?: ReactNode;
}) {
  const pressedAt = useRef(0);
  const startedByPress = useRef(false);
  const recording = recorder.state === "recording";
  const rows = Math.min(6, Math.max(2, text.split("\n").length));
  return (
    <div className="flex flex-col gap-3 border-t-[1.5px] border-rule-strong py-4">
      {blocked ? <p className="t-small" role="status">{disabledReason}</p> : null}
      {heard ? (
        <div className="t-small flex flex-wrap items-center gap-2">
          <span>{tx("Heard as")}</span>
          <Select size="sm" aria-label={tx("Spoken language")} value={heard.language} disabled={transcribing} onChange={(e) => onHeardLanguage(e.target.value as SingleLanguage)}>
            {SINGLE_LANGUAGES.map((l) => <option key={l} value={l} lang={l}>{LANGUAGE_NAMES[l]}</option>)}
          </Select>
          <span>{tx("Check the text, then send.")}</span>
        </div>
      ) : null}
      {recording ? <p className="t-small text-danger" role="status" aria-live="polite">{tx("Recording…")}{" "}<span className="tabular">{recorder.secondsLeft} s</span>{" "}{tx("left")}</p> : null}
      {recorder.state === "denied" ? <p className="t-small text-danger" role="alert">{tx("The microphone is blocked. Allow it in the browser to ask by voice.")}</p> : null}
      <div className="flex items-end gap-2">
        <IconButton
          icon={recording ? "stop" : "mic"} tone={recording ? "danger" : "default"} size="sm"
          label={recording ? tx("Stop recording") : tx("Record a question")} aria-keyshortcuts="M" aria-busy={transcribing || undefined}
          disabled={blocked || transcribing || recorder.state === "unsupported"}
          title={recorder.state === "unsupported" ? tx("This browser cannot record audio") : tx("Tap to start and stop, or hold to talk")}
          onPointerDown={() => {
            if (recording) { recorder.stop(); startedByPress.current = false; return; }
            pressedAt.current = Date.now();
            startedByPress.current = true;
            void recorder.start();
          }}
          onPointerUp={() => { // hold to talk: releasing after a long press ends the clip; a short tap keeps recording
            if (startedByPress.current && Date.now() - pressedAt.current > 600 && recording) recorder.stop();
            startedByPress.current = false;
          }}
          onClick={(e) => { if (e.detail === 0) { if (recording) recorder.stop(); else void recorder.start(); } }} // the keyboard
        />
        <Textarea
          ref={inputRef} value={text} rows={rows} disabled={blocked} aria-label={tx("Your question")} lang={heard ? heard.language : undefined}
          className="flex-1" placeholder={library ? tx("What did any lecture say about...") : tx("Ask a question...")}
          onChange={(e) => onText(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); onSubmit(); } }}
        />
        <IconButton icon="send" size="sm" tone={text.trim() ? "filled" : "default"} label={tx("Send the question")} aria-busy={sending || undefined}
          disabled={blocked || !text.trim() || sending} onClick={onSubmit} />
      </div>
      {children}
    </div>
  );
}
