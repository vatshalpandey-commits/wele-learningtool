import { Button, IconButton, Select, Slider } from "@/design";
import { formatTime } from "@/lib/format";
import { PLAYBACK_RATES } from "@/lib/prefs";
import { usePlayerState, usePlayerTime, type PlayerApi } from "./player/usePlayer";
import { tx } from "@/i18n";

/**
 * The player of Read mode (AUDIT_AND_UI_BLUEPRINT F4, 6.3): 56 px at the bottom, a 1.5 px ink rule above it, canvas fill.
 * Play or pause, the clock, a slim seek bar, speed, Ask and Show video. Under 640 px only play, the clock and Ask stay.
 */
export function MiniPlayer({ player, onAsk, onShowVideo }: { player: PlayerApi; onAsk: () => void; onShowVideo: () => void }) {
  const { playing, duration, rate } = usePlayerState(player);
  const time = usePlayerTime(player);
  return (
    <div role="region" aria-label={tx("Player")} data-testid="mini-player" className="sticky bottom-0 z-20 border-t-[1.5px] border-rule-strong bg-canvas pb-[env(safe-area-inset-bottom)]">
      <div className="page flex h-14 items-center gap-4">
        <IconButton icon={playing ? "pause" : "play"} size="sm" label={playing ? tx("Pause") : tx("Play")} aria-keyshortcuts="Space" onClick={player.toggle} />
        <span className="t-small tabular shrink-0 text-ink" aria-hidden>{formatTime(time, duration >= 3600)} / {formatTime(duration)}</span>
        <Slider
          label={tx("Seek")} className="hidden min-w-0 flex-1 sm:flex" min={0} max={Math.max(duration, 1)} step={1} value={[Math.min(time, Math.max(duration, 1))]}
          onValueChange={([v]) => player.seek(v)}
        />
        <Select size="sm" aria-label={tx("Playback speed")} className="tabular hidden w-20 sm:block" value={String(rate)} onChange={(e) => player.setRate(Number(e.target.value))}>
          {PLAYBACK_RATES.map((r) => <option key={r} value={r}>{r}×</option>)}
        </Select>
        <Button variant="text" size="sm" className="ms-auto sm:ms-0" onClick={onAsk}>{tx("Ask")}</Button>
        <Button variant="text" size="sm" className="hidden sm:inline-flex" onClick={onShowVideo}>{tx("Show video")}</Button>
      </div>
    </div>
  );
}
