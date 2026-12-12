import { Loader2 } from "lucide-react";
import { createContext, useContext, type ReactNode } from "react";
import { Notice, Rule } from "@/design";
import { tx } from "@/i18n";

/**
 * Where a setting stands after a change (AUDIT_AND_UI_BLUEPRINT 6.7): saving (the control is disabled, a spinner beside it),
 * saved (a visually hidden "Saved", no toast), or not saved (the control is back to its old value and a notice sits under
 * the row).
 */
export interface SaveState {
  saving: string | null;
  saved: string | null;
  failed: { id: string; message: string } | null;
}

export const SaveContext = createContext<SaveState>({ saving: null, saved: null, failed: null });

/** One setting as a hairline row: label and hint on the left, the control on the right (below it under 640 px). */
export function SettingRow({ id, label, hint, htmlFor, children }: {
  id: string; label: string; hint?: ReactNode; htmlFor?: string; children: ReactNode;
}) {
  const state = useContext(SaveContext);
  const saving = state.saving === id;
  return (
    <div className="border-b border-rule py-6" data-setting={id}>
      <div className="grid grid-cols-1 items-start gap-x-8 gap-y-4 sm:grid-cols-[1fr_auto]">
        <div className="flex flex-col gap-1">
          <label htmlFor={htmlFor} className="t-row">{label}</label>
          {hint ? <div className="t-small max-w-[60ch]">{hint}</div> : null}
        </div>
        <div className="flex items-center gap-3 sm:min-w-48 sm:justify-end">
          {saving ? <Loader2 className="size-4 animate-spin text-ink" strokeWidth={1.5} aria-hidden data-testid="saving" /> : null}
          {children}
        </div>
      </div>
      {state.saved === id ? <span role="status" className="sr-only">{tx("Saved")}</span> : null}
      {state.failed?.id === id ? <Notice tone="danger" className="mt-4">{state.failed.message}</Notice> : null}
    </div>
  );
}

/** A group of native radios (Appearance, Keyboard): a fieldset whose legend is the setting's label. */
export function RadioRow<T extends string>({ id, label, hint, name, value, options, onChange, disabled }: {
  id: string; label: string; hint?: ReactNode; name: string; value: T; options: { value: T; label: string }[]; onChange: (value: T) => void; disabled?: boolean;
}) {
  const state = useContext(SaveContext);
  return (
    <div className="border-b border-rule py-6" data-setting={id}>
      <fieldset className="m-0 min-w-0 border-0 p-0" disabled={disabled}>
        <legend className="t-row float-left w-full p-0">{label}</legend>
        {hint ? <div className="t-small clear-both mt-1 max-w-[60ch]">{hint}</div> : <div className="clear-both" />}
        <div className="mt-4 flex flex-wrap gap-x-8 gap-y-3">
          {options.map((option) => (
            <label key={option.value} className="flex min-h-6 items-center gap-3 text-ink">
              <input
                type="radio" name={name} value={option.value} checked={value === option.value} onChange={() => onChange(option.value)}
                className="size-5 shrink-0 accent-[var(--cta)]"
              />
              <span className="t-body text-ink">{option.label}</span>
            </label>
          ))}
        </div>
      </fieldset>
      {state.saved === id ? <span role="status" className="sr-only">{tx("Saved")}</span> : null}
    </div>
  );
}

/** A section that starts with the strong rule and its `t-title` (6.7). `id` is the anchor the page's list links to. */
export function SettingsSection({ id, title, children }: { id: string; title: string; children: ReactNode }) {
  return (
    <section id={id} aria-labelledby={`${id}-h`} className="scroll-mt-[calc(var(--bar-h)+16px)]">
      <Rule strong />
      <h2 id={`${id}-h`} className="t-title py-6">{title}</h2>
      <div className="border-t border-rule">{children}</div>
    </section>
  );
}
