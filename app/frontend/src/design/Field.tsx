/**
 * Inputs (AUDIT_AND_UI_BLUEPRINT 5.6.6): Input, Textarea, a native Select, and `Field`, which gives a control its
 * visible label 8 px above it and its error line below it. A placeholder is never the only label.
 */
import * as React from "react";
import { cn } from "@/lib/utils";

type FieldSize = "md" | "sm";

const BOX = "w-full rounded-md border border-control bg-canvas text-ink placeholder:text-body hover:border-ink focus-visible:border-ink disabled:pointer-events-none disabled:opacity-40 aria-invalid:border-danger";
const HEIGHT: Record<FieldSize, string> = { md: "h-12 px-4 text-base", sm: "h-9 px-4 text-sm" };

export interface InputProps extends Omit<React.InputHTMLAttributes<HTMLInputElement>, "size"> {
  size?: FieldSize;
  /** The home screen's question field: no box, a 1.5 px rule under it, 64 px tall, 20 px text. */
  variant?: "box" | "hero";
}

export const Input = React.forwardRef<HTMLInputElement, InputProps>(({ size = "md", variant = "box", className, ...props }, ref) => (
  <input
    ref={ref}
    className={cn(
      variant === "hero"
        ? "h-16 w-full rounded-none border-0 border-b-[1.5px] border-rule-strong bg-transparent px-0 text-xl text-ink placeholder:text-body disabled:opacity-40"
        : cn(BOX, HEIGHT[size]),
      className,
    )}
    {...props}
  />
));
Input.displayName = "Input";

export const Textarea = React.forwardRef<HTMLTextAreaElement, React.TextareaHTMLAttributes<HTMLTextAreaElement>>(
  ({ className, rows = 2, ...props }, ref) => (
    <textarea ref={ref} rows={rows} className={cn(BOX, "min-h-12 resize-none px-4 py-3 text-base", className)} {...props} />
  ),
);
Textarea.displayName = "Textarea";

export interface SelectProps extends Omit<React.SelectHTMLAttributes<HTMLSelectElement>, "size"> {
  size?: FieldSize;
}

/** A native select: keyboard and screen-reader behaviour come from the browser. */
export const Select = React.forwardRef<HTMLSelectElement, SelectProps>(({ size = "md", className, children, ...props }, ref) => (
  <select ref={ref} className={cn(BOX, HEIGHT[size], "w-auto", className)} {...props}>
    {children}
  </select>
));
Select.displayName = "Select";

export function Label({ className, ...props }: React.LabelHTMLAttributes<HTMLLabelElement>) {
  return <label className={cn("t-small font-medium text-ink", className)} {...props} />;
}

type ControlProps = { id?: string; "aria-invalid"?: boolean; "aria-describedby"?: string };

/**
 * A labelled control. The child gets the id, `aria-invalid` and `aria-describedby`. `hideLabel` keeps the label for
 * screen readers only (the two search fields, which show a placeholder).
 */
export function Field({ label, hint, error, hideLabel, className, children }: {
  label: string; hint?: React.ReactNode; error?: string | null; hideLabel?: boolean; className?: string;
  children: React.ReactElement<ControlProps>;
}) {
  const auto = React.useId();
  const id = children.props.id ?? auto;
  const hintId = hint ? `${id}-hint` : undefined;
  const errorId = error ? `${id}-error` : undefined;
  const describedBy = [children.props["aria-describedby"], hintId, errorId].filter(Boolean).join(" ") || undefined;
  return (
    <div className={cn("flex flex-col gap-2", className)}>
      <Label htmlFor={id} className={hideLabel ? "sr-only" : undefined}>{label}</Label>
      {React.cloneElement(children, { id, "aria-invalid": error ? true : children.props["aria-invalid"], "aria-describedby": describedBy })}
      {hint ? <p id={hintId} className="t-small">{hint}</p> : null}
      {error ? <p id={errorId} className="t-small text-danger">{error}</p> : null}
    </div>
  );
}
