import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ApiError } from "@/api/client";
import { useGpu, useHealth, useModels, usePatchSettings, useSettings } from "@/api/hooks";
import type { Settings, SettingsPatch } from "@/contracts/_generated";
import { Button, Details, Input, Notice, PageIntro, PageIntroSkeleton, Select, SplitLayout, Slider, StatusDot, Switch } from "@/design";
import { chapterChecksOn } from "@/features/quiz";
import { formatBytes } from "@/lib/format";
import { messageFor } from "@/lib/messages";
import { writePref } from "@/lib/prefs";
import { AppearanceSection } from "./AppearanceSection";
import { BackupsSection } from "./BackupsSection";
import { DiagnosticsSection } from "./DiagnosticsSection";
import { KeyboardSection } from "./KeyboardSection";
import { SaveContext, SettingRow, SettingsSection, type SaveState } from "./SettingRow";
import { LOCALES, type Locale, N, getLocale, plural, tx } from "@/i18n";

export { looksLikeOneDrive } from "./BackupsSection";

const SECTIONS = [
  ["study", N("Study")], ["languages", N("Languages")], ["appearance", N("Appearance")], ["keyboard", N("Keyboard")], ["processing", N("Processing")],
  ["privacy", N("Privacy")], ["backups", N("Backups")], ["diagnostics", N("Diagnostics")], ["system", N("System")],
] as const;

/** Settings (SETTINGS_STORAGE_AND_BUNDLES; AUDIT_AND_UI_BLUEPRINT 6.7): every change saves at once. */
export function SettingsPage() {
  const settings = useSettings();
  const patch = usePatchSettings();
  const health = useHealth();
  const models = useModels();
  const gpu = useGpu();
  const [watch, setWatch] = useState("");
  const [threshold, setThreshold] = useState(0.9);
  const [checks, setChecks] = useState(() => chapterChecksOn());
  const [state, setState] = useState<SaveState>({ saving: null, saved: null, failed: null });
  const s = settings.data;
  useEffect(() => {
    if (s) { setWatch(s.watch_folder ?? ""); setThreshold(s.near_duplicate_threshold); }
  }, [s]);

  const saved = (id: string) => setState({ saving: null, saved: id, failed: null });
  const save = (id: string, change: SettingsPatch) => {
    setState({ saving: id, saved: null, failed: null });
    patch.mutate(change, {
      onSuccess: () => saved(id),
      onError: (error) => {
        setState({ saving: null, saved: null, failed: { id, message: error instanceof ApiError && error.code === "E_VALIDATION" ? error.message : messageFor(error instanceof ApiError ? error.code : null, tx("That setting was not saved. It is back to what it was.")) } });
        if (s) { setWatch(s.watch_folder ?? ""); setThreshold(s.near_duplicate_threshold); }
      },
    });
  };

  const intro = <PageIntro eyebrow={tx("Settings")} title={<>{tx("Make WeLe")}{" "}<em>{tx("yours.")}</em></>} lead={tx("Every change is saved as you make it.")} />;
  const page = (children: React.ReactNode) => <div className="page pt-8 lg:pt-16">{children}</div>;
  if (settings.isLoading) return page(<div className="flex max-w-[44ch] flex-col gap-6">{intro}<p className="t-small" role="status">{tx("Loading…")}</p><PageIntroSkeleton /></div>);
  if (!s) {
    const code = settings.error instanceof ApiError ? settings.error.code : null;
    return page(
      <div className="flex max-w-[60ch] flex-col gap-6">
        {intro}
        <Notice tone="danger" action={<Button variant="text" size="sm" onClick={() => void settings.refetch()}>{tx("Try again")}</Button>}>{tx("The settings did not load.")}</Notice>
        <Details code={code}>{settings.error?.message}</Details>
      </div>,
    );
  }
  const guard = health.data?.offline_guard;
  const busy = (id: string) => state.saving === id;

  const context = (
    <div className="flex flex-col gap-12">
      {intro}
      <nav aria-label={tx("Settings sections")}>
        <ul className="m-0 flex list-none flex-wrap gap-x-6 gap-y-3 p-0">
          {SECTIONS.map(([id, title]) => <li key={id}><Button asChild variant="text"><a href={`#${id}`}>{tx(title)}</a></Button></li>)}
        </ul>
      </nav>
    </div>
  );

  return page(
    <SaveContext.Provider value={state}>
      <SplitLayout variant="A" context={context}>
        <div className="flex flex-col gap-16">
          <SettingsSection id="study" title={tx("Study")}>
            <SettingRow id="chapter_checks" label={tx("Offer a check when I finish a chapter")} htmlFor="chapter-checks"
              hint={tx("When you finish a chapter by watching, a line under the seek bar offers two questions about it. Check yourself in the outline is always there.")}>
              <Switch className="inline-target" id="chapter-checks" checked={checks} onCheckedChange={(on) => { setChecks(on); writePref("chapter_checks", on); saved("chapter_checks"); }} />
            </SettingRow>
          </SettingsSection>

          <SettingsSection id="languages" title={tx("Languages")}>
            <SettingRow id="ui_locale" label={tx("Interface language")} htmlFor="ui-locale"
              hint={tx("The words of WeLe itself. हिन्दी, தமிழ் and മലയാളം are drafts a native reader has not checked yet. Lectures and answers keep their own languages.")}>
              <Select id="ui-locale" size="sm" disabled={busy("ui_locale")} value={s.ui_locale ?? "browser"}
                onChange={(e) => save("ui_locale", { ui_locale: e.target.value === "browser" ? null : (e.target.value as Locale) })}>
                <option value="browser">{tx("Same as this browser")}</option>
                {LOCALES.map((l) => <option key={l.code} value={l.code} lang={l.code}>{l.name}</option>)}
              </Select>
            </SettingRow>
            <SettingRow id="romanized_answers" label={tx("Answers to questions typed in Latin letters")} htmlFor="romanized">
              <Select id="romanized" size="sm" disabled={busy("romanized_answers")} value={s.romanized_answers} onChange={(e) => save("romanized_answers", { romanized_answers: e.target.value as Settings["romanized_answers"] })}>
                <option value="native">{tx("Native script")}</option><option value="latin">{tx("Latin letters")}</option>
              </Select>
            </SettingRow>
            <SettingRow id="voice_auto_send" label={tx("Voice questions")} htmlFor="voice-auto" hint={tx("Send automatically after transcription. A language that was only guessed with low confidence is always confirmed first.")}>
              <Switch className="inline-target" id="voice-auto" disabled={busy("voice_auto_send")} checked={s.voice_auto_send} onCheckedChange={(v) => save("voice_auto_send", { voice_auto_send: v })} />
            </SettingRow>
            <SettingRow id="rerank_enabled" label={tx("Multilingual reranking")} htmlFor="rerank" hint={tx("Re-scores search results with a second model. It stays off until the bake-off confirms that it helps; no bake-off result exists yet.")}>
              <Switch className="inline-target" id="rerank" disabled={busy("rerank_enabled")} checked={s.rerank_enabled} onCheckedChange={(v) => save("rerank_enabled", { rerank_enabled: v })} />
            </SettingRow>
          </SettingsSection>

          <SettingsSection id="appearance" title={tx("Appearance")}><AppearanceSection onSaved={saved} /></SettingsSection>
          <SettingsSection id="keyboard" title={tx("Keyboard")}><KeyboardSection onSaved={saved} /></SettingsSection>

          <SettingsSection id="processing" title={tx("Processing")}>
            <SettingRow id="foreign_models_policy" label={tx("When other apps' AI models are using the graphics card")} htmlFor="policy"
              hint={tx("Unloading interrupts tools such as a coding agent; they reload their model on the next request.")}>
              <Select id="policy" size="sm" disabled={busy("foreign_models_policy")} value={s.foreign_models_policy} onChange={(e) => save("foreign_models_policy", { foreign_models_policy: e.target.value as Settings["foreign_models_policy"] })}>
                <option value="evict">{tx("Unload them")}</option><option value="wait">{tx("Wait until the graphics card is free")}</option>
              </Select>
            </SettingRow>
            <SettingRow id="near_duplicate_threshold" label={tx("Near-duplicate sensitivity")} hint={tx("How alike two videos must be before WeLe asks whether to keep both.")}>
              <div className="flex w-56 items-center gap-3">
                <Slider label={tx("Near-duplicate sensitivity")} min={0.8} max={0.98} step={0.01} value={[threshold]} disabled={busy("near_duplicate_threshold")}
                  onValueChange={([v]) => setThreshold(v)} onValueCommit={([v]) => save("near_duplicate_threshold", { near_duplicate_threshold: Math.round(v * 100) / 100 })} />
                <span className="t-small tabular w-10 text-ink">{threshold.toFixed(2)}</span>
              </div>
            </SettingRow>
            <SettingRow id="watch_folder" label={tx("Watch folder")} htmlFor="watch" hint={tx("A folder on this PC, outside OneDrive. Files dropped there are added automatically, then moved into added/, duplicates/ or failed/ inside it.")}>
              <Input id="watch" size="sm" className="w-72" value={watch} placeholder={tx("Off")} maxLength={240} disabled={busy("watch_folder")} onChange={(e) => setWatch(e.target.value)}
                onBlur={() => { const v = watch.trim() || null; if (v !== s.watch_folder) save("watch_folder", { watch_folder: v }); }}
                onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); }} />
            </SettingRow>
          </SettingsSection>

          <SettingsSection id="privacy" title={tx("Privacy")}>
            <SettingRow id="offline_guard_enabled" label={tx("Offline guard")} htmlFor="offline-guard" hint={tx("Blocks every connection except the ones WeLe needs on this PC.")}>
              <StatusDot tone={guard?.enabled ? "done" : "attention"}>{guard?.enabled ? tx("On") : tx("Off")}</StatusDot>
              <Switch className="inline-target" id="offline-guard" disabled={busy("offline_guard_enabled")} checked={s.offline_guard_enabled} onCheckedChange={(v) => save("offline_guard_enabled", { offline_guard_enabled: v })} />
            </SettingRow>
            <SettingRow id="self_test" label={tx("Last self-test")}><span className="t-small text-ink">{guard?.last_self_test_at ? new Date(guard.last_self_test_at).toLocaleString(getLocale()) : tx("Not passed yet")}</span></SettingRow>
            <SettingRow id="blocked" label={tx("Blocked in the last 24 hours")}><span className="t-small tabular text-ink">{plural(guard?.blocked_last_24h ?? 0, "1 connection attempt", "{count} connection attempts")}</span></SettingRow>
            <SettingRow id="qa_history_days" label={tx("Keep question history")} htmlFor="qa-history" hint={tx("Older questions and their answers are deleted. Questions still being answered are never touched.")}>
              <Select id="qa-history" size="sm" disabled={busy("qa_history_days")} value={String(s.qa_history_days ?? "forever")}
                onChange={(e) => save("qa_history_days", { qa_history_days: e.target.value === "forever" ? null : (Number(e.target.value) as 90 | 365) })}>
                <option value="forever">{tx("Forever")}</option><option value="365">{tx("1 year")}</option><option value="90">{tx("90 days")}</option>
              </Select>
            </SettingRow>
          </SettingsSection>

          <SettingsSection id="backups" title={tx("Backups")}><BackupsSection s={s} save={save} /></SettingsSection>
          <SettingsSection id="diagnostics" title={tx("Diagnostics")}><DiagnosticsSection /></SettingsSection>

          <SettingsSection id="system" title={tx("System")}>
            <SettingRow id="setup" label={tx("Setup")} hint={tx("The checks, model downloads and a test video, as on the first start.")}>
              <Button asChild variant="secondary" size="sm"><Link to="/setup">{tx("Run setup again")}</Link></Button>
            </SettingRow>
            <SettingRow id="versions" label={tx("Versions")}><span className="t-small text-ink">{tx("WeLe {version} · pipeline {pipeline}", { version: health.data?.version ?? "?", pipeline: health.data?.pipeline_version ?? "?" })}</span></SettingRow>
            <SettingRow id="disk" label={tx("Free disk")}><span className="t-small tabular text-ink">{health.data ? formatBytes(health.data.disk_free_bytes) : ""}</span></SettingRow>
            <SettingRow id="cpu_models" label={tx("Loaded CPU models")} hint={tx("Loaded when first needed, unloaded after 10 minutes idle.")}>
              <span className="t-small max-w-72 text-ink sm:text-right">{health.data?.loaded_cpu_models?.length ? health.data.loaded_cpu_models.join(", ") : tx("None")}</span>
            </SettingRow>
            <SettingRow id="gpu" label={tx("Graphics card")}>
              {gpu.data
                ? <span className="t-small tabular text-ink sm:text-right">{gpu.data.name}<br />{gpu.data.vram_used_mb} / {gpu.data.vram_total_mb} MB · {gpu.data.temperature_c != null ? `${Math.round(gpu.data.temperature_c)} °C` : "n/a"}{gpu.data.throttled ? " · throttled" : ""}</span>
                : <span className="t-small">{tx("Not available")}</span>}
            </SettingRow>
            <div className="border-b border-rule py-6">
              <h3 className="t-row">{tx("Models")}</h3>
              <div className="mt-3 overflow-x-auto">
                <table className="t-small w-full text-left">
                  <thead className="text-ink"><tr className="border-b border-rule"><th scope="col" className="py-2 font-medium">{tx("Role")}</th><th scope="col" className="font-medium">{tx("Model")}</th><th scope="col" className="font-medium">{tx("Revision")}</th></tr></thead>
                  <tbody>
                    {(models.data ?? []).map((m) => (
                      <tr key={m.model_key} className="border-b border-rule"><td className="py-2">{m.role}</td><td lang="en">{m.model_id}</td><td className="tabular">{m.revision.slice(0, 12)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </SettingsSection>
        </div>
      </SplitLayout>
    </SaveContext.Provider>,
  );
}
