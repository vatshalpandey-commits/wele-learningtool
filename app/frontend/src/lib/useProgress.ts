import { useEffect, useState } from "react";
import { PROGRESS_EVENT, readProgress, type Progress } from "./store/progress";

/** A lecture's chapter progress (F2), kept current when it is written anywhere in the app. */
export function useProgress(videoId: string, durationS?: number | null): Progress {
  const [progress, setProgress] = useState<Progress>(() => readProgress(videoId, durationS));
  useEffect(() => {
    setProgress(readProgress(videoId, durationS));
    const on = (e: Event) => { if ((e as CustomEvent<{ videoId: string }>).detail?.videoId === videoId) setProgress(readProgress(videoId, durationS)); };
    window.addEventListener(PROGRESS_EVENT, on);
    return () => window.removeEventListener(PROGRESS_EVENT, on);
  }, [videoId, durationS]);
  return progress;
}
