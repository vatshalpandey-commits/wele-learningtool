/** Text that turns into a field when clicked. Enter saves, Escape cancels. No pencil icon (5.5): the text underlines on hover. */
import * as React from "react";
import { useEffect, useRef, useState } from "react";
import { Input } from "@/design/Field";
import { IconButton } from "@/design/IconButton";
import { cn } from "@/lib/utils";
import { tx } from "@/i18n";

export function InlineEdit({ value, onSave, label, placeholder, className, startEditing = false, children }: {
  value: string; onSave: (value: string) => void; label: string; placeholder?: string; className?: string;
  startEditing?: boolean; children?: React.ReactNode;
}) {
  const [editing, setEditing] = useState(startEditing);
  const [draft, setDraft] = useState(value);
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (editing) {
      setDraft(value);
      input.current?.select();
    }
  }, [editing, value]);

  if (!editing) {
    return (
      <button
        type="button"
        className={cn("inline-target max-w-full text-left decoration-1 underline-offset-4 hover:underline", className)}
        onClick={() => setEditing(true)}
        aria-label={tx("{label}: {value}. Click to change", { label, value })}
      >
        {children ?? value}
      </button>
    );
  }
  const save = () => {
    const clean = draft.trim();
    if (clean && clean !== value) onSave(clean);
    setEditing(false);
  };
  return (
    <form className="flex items-center gap-2" onSubmit={(e) => { e.preventDefault(); save(); }}>
      <Input
        ref={input} size="sm" value={draft} onChange={(e) => setDraft(e.target.value)} aria-label={label} placeholder={placeholder}
        maxLength={200} autoFocus
        onKeyDown={(e) => { if (e.key === "Escape") { e.stopPropagation(); setEditing(false); } }}
      />
      <IconButton icon="check" label={tx("Save")} size="sm" type="submit" />
      <IconButton icon="x" label={tx("Cancel")} size="sm" onClick={() => setEditing(false)} />
    </form>
  );
}
