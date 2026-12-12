import { useCallback, useEffect, useRef, useState } from "react";

export const MAX_RECORD_S = 30;

export type RecorderState = "idle" | "recording" | "unsupported" | "denied";

/**
 * Voice recording for questions (PLAYER_WORKSPACE "Question panel behaviour"): up to 30 s of Opus/WebM, with a countdown.
 * `start` begins and `stop` ends (or the 30 s limit does); the clip is handed to `onClip`. The browser asks for the
 * microphone on the first start. The clip stays in memory: it is uploaded for transcription and never stored.
 */
export function useRecorder(onClip: (clip: Blob) => void) {
  const onClipRef = useRef(onClip);
  onClipRef.current = onClip;
  const [state, setState] = useState<RecorderState>(
    typeof MediaRecorder === "undefined" || !navigator.mediaDevices?.getUserMedia ? "unsupported" : "idle",
  );
  const [secondsLeft, setSecondsLeft] = useState(MAX_RECORD_S);
  const recorder = useRef<MediaRecorder | null>(null);
  const chunks = useRef<Blob[]>([]);
  const timer = useRef<number | null>(null);

  const clear = useCallback(() => {
    if (timer.current !== null) window.clearInterval(timer.current);
    timer.current = null;
    recorder.current?.stream.getTracks().forEach((t) => t.stop());
  }, []);

  const stop = useCallback(() => {
    const active = recorder.current;
    if (active && active.state !== "inactive") active.stop();
  }, []);

  const start = useCallback(async (): Promise<boolean> => {
    if (state === "unsupported") return false;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
      const mime = MediaRecorder.isTypeSupported("audio/webm;codecs=opus") ? "audio/webm;codecs=opus" : undefined;
      const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
      chunks.current = [];
      rec.ondataavailable = (e) => { if (e.data.size > 0) chunks.current.push(e.data); };
      rec.onstop = () => {
        clear();
        setState("idle");
        if (chunks.current.length) onClipRef.current(new Blob(chunks.current, { type: rec.mimeType || "audio/webm" }));
      };
      recorder.current = rec;
      rec.start();
      setState("recording");
      setSecondsLeft(MAX_RECORD_S);
      const begun = Date.now();
      timer.current = window.setInterval(() => {
        const left = Math.max(0, MAX_RECORD_S - Math.floor((Date.now() - begun) / 1000));
        setSecondsLeft(left);
        if (left === 0) stop();
      }, 250);
      return true;
    } catch {
      setState("denied");
      return false;
    }
  }, [clear, state, stop]);

  useEffect(() => () => {
    onClipRef.current = () => undefined; // leaving the screen cancels the recording
    clear();
    if (recorder.current && recorder.current.state !== "inactive") recorder.current.stop();
  }, [clear]);

  return { state, secondsLeft, start, stop };
}
