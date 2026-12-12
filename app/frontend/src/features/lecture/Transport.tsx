import type { TranscriptView } from "@/api/keys";
import { IconButton, Menu, MenuContent, MenuRadioGroup, MenuRadioItem, MenuTrigger, Select, Slider } from "@/design";
import { LANGUAGE_NAMES, formatTime } from "@/lib/format";
import { PLAYBACK_RATES } from "@/lib/prefs";
import { usePlayerState, usePlayerTime, type PlayerApi } from "./player/usePlayer";
import { tx } from "@/i18n";

export const CAPTION_VIEWS: { view: TranscriptView; label: string; lang: string }[] = [
  { view: "orig", get label() { return tx("Original"); }, lang: "en" }, { view: "en", label: "English", lang: "en" },
  { view: "hi", label: LANGUAGE_NAMES.hi, lang: "hi" }, { view: "ta", label: LANGUAGE_NAMES.ta, lang: "ta" }, { view: "ml", label: LANGUAGE_NAMES.ml, lang: "ml" },
];

const OFF = "off";

/** The captions choice: a menu whose chosen item has `Check` at its right (6.2, captions). */
function CaptionsMenu({ value, onChange }: { value: TranscriptView | null; onChange: (view: TranscriptView | null) => void }) {
  return (
    <Menu>
      <MenuTrigger asChild>
        <IconButton icon="captions" size="sm" label={tx("Captions: {v1}", { v1: value ? CAPTION_VIEWS.find((c) => c.view === value)?.label : "off" })} aria-pressed={!!value} />
      </MenuTrigger>
      <MenuContent>
        <MenuRadioGroup value={value ?? OFF} onValueChange={(v) => onChange(v === OFF ? null : (v as TranscriptView))}>
          <MenuRadioItem value={OFF}>{tx("Off")}</MenuRadioItem>
          {CAPTION_VIEWS.map((c) => <MenuRadioItem key={c.view} value={c.view}><span lang={c.lang}>{c.label}</span></MenuRadioItem>)}
        </MenuRadioGroup>
      </MenuContent>
    </Menu>
  );
}

/**
 * The transport (AUDIT_AND_UI_BLUEPRINT 5.6.11): one row, 12 px under the video. Play or pause and the clock at the left;
 * speed, captions, mute, volume (not under 640 px) and full screen at the right. Only the clock re-renders on a tick (H1).
 */
export function Transport({ player, captions, onCaptions }: { player: PlayerApi; captions: TranscriptView | null; onCaptions: (v: TranscriptView | null) => void }) {
  const { playing, duration, rate, muted, volume } = usePlayerState(player);
  return (
    <div className="mt-3 flex items-center gap-4">
      <IconButton icon={playing ? "pause" : "play"} label={playing ? tx("Pause") : tx("Play")} aria-keyshortcuts="Space" onClick={player.toggle} />
      <Clock player={player} duration={duration} />
      <div className="ml-auto flex items-center gap-2">
        <Select size="sm" aria-label={tx("Playback speed")} className="tabular w-20" value={String(rate)} onChange={(e) => player.setRate(Number(e.target.value))}>
          {PLAYBACK_RATES.map((r) => <option key={r} value={r}>{r}×</option>)}
        </Select>
        <CaptionsMenu value={captions} onChange={onCaptions} />
        <IconButton icon={muted || volume === 0 ? "muted" : "volume"} size="sm" label={muted ? tx("Unmute") : tx("Mute")} onClick={player.toggleMute} />
        <Slider label={tx("Volume")} className="hidden w-20 sm:flex" min={0} max={1} step={0.05} value={[muted ? 0 : volume]} onValueChange={([v]) => player.setVolume(v)} />
        <IconButton icon="fullscreen" size="sm" label={tx("Full screen")} onClick={player.fullscreen} />
      </div>
    </div>
  );
}

/** The clock re-renders on every tick; the rest of the transport does not (H1). */
function Clock({ player, duration }: { player: PlayerApi; duration: number }) {
  const time = usePlayerTime(player);
  return <span className="t-small tabular text-ink" aria-hidden>{formatTime(time, duration >= 3600)} / {formatTime(duration)}</span>;
}
