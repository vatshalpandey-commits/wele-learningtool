/**
 * The hairline row (AUDIT_AND_UI_BLUEPRINT 5.6.4) and the list that holds it.
 *
 *   ─────────────────────────────────────────────  1 px rule
 *    [lead]   Title (t-row)                    ( + )
 *             meta line (t-small)
 *             body, only when open
 *
 * The list starts with the 1.5 px strong rule. With `roving`, the list is one tab stop: Up and Down move between row
 * heads, Home and End jump, Enter activates the title, Space or Right opens a row, Left closes it.
 */
import * as React from "react";
import { Link } from "react-router-dom";
import { IconButton, type IconName } from "@/design/IconButton";
import { ROVING_ITEM, useRovingFocus } from "@/design/useRovingFocus";
import { cn } from "@/lib/utils";

const RovingContext = React.createContext(false);

export function AccordionList({ roving = false, ordered = false, className, children, ...props }: {
  roving?: boolean; ordered?: boolean; className?: string; children: React.ReactNode;
} & Omit<React.HTMLAttributes<HTMLUListElement>, "children">) {
  const { ref, onKeyDown, onFocus } = useRovingFocus<HTMLUListElement>({ orientation: "vertical" });
  const List = ordered ? "ol" : "ul";
  return (
    <RovingContext.Provider value={roving}>
      <List
        ref={ref as React.Ref<HTMLUListElement & HTMLOListElement>}
        className={cn("m-0 list-none border-t-[1.5px] border-rule-strong p-0", className)}
        onKeyDown={roving ? onKeyDown : undefined}
        onFocus={roving ? onFocus : undefined}
        {...props}
      >
        {children}
      </List>
    </RovingContext.Provider>
  );
}

export interface AccordionRowProps {
  /** The row's name in plain text: the accessible name of its trigger. */
  label: string;
  title: React.ReactNode;
  meta?: React.ReactNode;
  /** A time, a number ("01"), a 96 × 54 thumbnail or a checkbox. */
  lead?: React.ReactNode;
  /** The lead's width in px, so the body lines up with the title (from 640 px). */
  leadWidth?: number;
  /** The row's main action: the title becomes a button. */
  onTitle?: () => void;
  /** The row's main action: the title becomes a link. */
  to?: string;
  headingLevel?: 2 | 3 | 4;
  /** What opens under the head. Without a body the row ends with `trailing` (or nothing). */
  body?: React.ReactNode;
  open?: boolean;
  defaultOpen?: boolean;
  onOpenChange?: (open: boolean) => void;
  /** Mount the body only when open. By default it stays mounted and is hidden. */
  lazy?: boolean;
  /** For a row without a body: usually an `IconButton` with `arrow-right`. */
  trailing?: React.ReactNode;
  className?: string;
  /** Extra attributes for the `<li>` (`data-testid`, `data-status`, …). */
  liProps?: React.LiHTMLAttributes<HTMLLIElement> & Record<`data-${string}`, string | number | boolean | undefined>;
}

export function AccordionRow({
  label, title, meta, lead, leadWidth = 0, onTitle, to, headingLevel = 3, body, open: openProp, defaultOpen = false,
  onOpenChange, lazy = false, trailing, className, liProps,
}: AccordionRowProps) {
  const roving = React.useContext(RovingContext);
  const [openState, setOpenState] = React.useState(defaultOpen);
  const open = openProp ?? openState;
  const setOpen = (next: boolean) => {
    if (openProp === undefined) setOpenState(next);
    onOpenChange?.(next);
  };
  const bodyId = React.useId();
  const hasBody = body !== undefined && body !== null && body !== false;
  const titleIsControl = Boolean(onTitle || to);
  const rovingAttr = roving ? { [ROVING_ITEM]: "" } : {};

  // Space or Right opens, Left closes, on the focused head (roving lists only). Space must not also click the title.
  const onHeadKey = (event: React.KeyboardEvent<HTMLElement>) => {
    if (!roving || !hasBody) return;
    if (event.key === " " || event.key === "Spacebar" || event.key === "ArrowRight") {
      event.preventDefault();
      if (!open) setOpen(true);
    } else if (event.key === "ArrowLeft") {
      event.preventDefault();
      setOpen(false);
    }
  };
  const swallowSpaceUp = (event: React.KeyboardEvent<HTMLElement>) => {
    if (roving && hasBody && (event.key === " " || event.key === "Spacebar")) event.preventDefault();
  };

  const Heading = `h${headingLevel}` as "h2" | "h3" | "h4";
  const titleClass = "t-row min-w-0 text-left";
  let titleNode: React.ReactNode;
  if (onTitle) {
    titleNode = (
      <button type="button" className={cn(titleClass, "hover:underline")} onClick={onTitle} onKeyDown={onHeadKey} onKeyUp={swallowSpaceUp} {...rovingAttr}>
        {title}
      </button>
    );
  } else if (to) {
    titleNode = (
      <Link to={to} className={cn(titleClass, "hover:underline")} onKeyDown={onHeadKey} {...rovingAttr}>{title}</Link>
    );
  } else {
    titleNode = <Heading className={titleClass}>{title}</Heading>;
  }

  const icon: IconName = open ? "minus" : "plus";
  return (
    <li className={cn("border-b border-rule", className)} data-open={open || undefined} {...liProps}>
      <div className={cn("-mx-4 flex items-center gap-4 px-4 py-6 hover:bg-surface lg:py-7", open && hasBody && "bg-surface")} data-row-head="">
        {lead !== undefined && lead !== null ? <div className="shrink-0">{lead}</div> : null}
        <div className="flex min-w-0 flex-1 flex-col gap-1">
          {titleNode}
          {meta ? <div className="t-small">{meta}</div> : null}
        </div>
        {hasBody ? (
          <IconButton
            icon={icon}
            label={label}
            aria-expanded={open}
            aria-controls={bodyId}
            onClick={() => setOpen(!open)}
            tabIndex={roving && titleIsControl ? -1 : undefined}
            onKeyDown={titleIsControl ? undefined : onHeadKey}
            onKeyUp={titleIsControl ? undefined : swallowSpaceUp}
            {...(roving && !titleIsControl ? rovingAttr : {})}
          />
        ) : trailing}
      </div>
      {hasBody && (!lazy || open) ? (
        <div
          id={bodyId}
          hidden={!open}
          className="-mx-4 bg-surface px-4 pb-7 sm:pr-[4.5rem] sm:pl-[calc(var(--lead-indent)+1rem)]"
          style={{ "--lead-indent": `${lead !== undefined && lead !== null ? leadWidth + 16 : 0}px` } as React.CSSProperties}
        >
          {body}
        </div>
      ) : null}
    </li>
  );
}
