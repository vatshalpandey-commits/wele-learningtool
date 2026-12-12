/**
 * The navigation (AUDIT_AND_UI_BLUEPRINT 5.6.9, ADR-0021): a sticky 64 px bar with the wordmark, five text links and
 * "Add lectures". Under 1024 px the links move into a sheet opened by "Menu". It replaces ADR-0016's left rail.
 */
import { useState } from "react";
import { Link, NavLink } from "react-router-dom";
import { Button, IconCircle, Sheet, SheetContent } from "@/design";
import { cn } from "@/lib/utils";
import { tx } from "@/i18n";

/** Where everything lives, in the words a learner would use. */
export const NAV: { to: string; label: string; end?: boolean }[] = [
  { to: "/", get label() { return tx("Learn"); }, end: true },
  { to: "/jobs", get label() { return tx("Activity"); } },
  { to: "/bundles", get label() { return tx("Share"); } },
  { to: "/storage", get label() { return tx("Storage"); } },
  { to: "/settings", get label() { return tx("Settings"); } },
];

function countLabel(label: string, to: string, active: number): string | undefined {
  return to === "/jobs" && active > 0 ? `${label}, ${active} in progress` : undefined;
}

function BarLink({ to, label, end, active }: { to: string; label: string; end?: boolean; active: number }) {
  return (
    <NavLink
      to={to}
      end={end}
      aria-label={countLabel(label, to, active)}
      className={({ isActive }) => cn(
        "flex items-center gap-2 text-[0.9375rem] font-medium text-body hover:text-ink",
        isActive && "font-semibold text-ink",
      )}
    >
      {({ isActive }) => (
        <>
          {isActive ? <span className="size-2 shrink-0 rounded-full bg-accent" aria-hidden data-testid="nav-current-dot" /> : null}
          {label}
          {to === "/jobs" && active > 0 ? <span className="tabular text-ink" aria-hidden>{active}</span> : null}
        </>
      )}
    </NavLink>
  );
}

export function TopBar({ active, onAdd, minimal = false }: {
  /** Work in progress, shown after "Activity". */
  active: number;
  onAdd: () => void;
  /** Only the wordmark (the Set up screen). */
  minimal?: boolean;
}) {
  const [menuOpen, setMenuOpen] = useState(false);
  return (
    <header className="sticky top-0 z-30 h-(--bar-h) border-b border-rule bg-canvas" data-testid="top-bar">
      <div className="page flex h-full items-center">
        <Link to="/" className="text-xl font-bold tracking-[-0.03em] text-ink">{tx("WeLe")}</Link>
        {minimal ? null : (
          <>
            <nav aria-label={tx("Main")} className="ms-12 hidden items-center gap-8 lg:flex">
              {NAV.map((item) => <BarLink key={item.to} {...item} active={active} />)}
            </nav>
            <div className="ms-auto flex items-center gap-6">
              <Button size="sm" onClick={onAdd}>{tx("Add lectures")}</Button>
              <Button variant="text" className="lg:hidden" aria-expanded={menuOpen} onClick={() => setMenuOpen(true)}>{tx("Menu")}</Button>
            </div>
            <Sheet open={menuOpen} onOpenChange={setMenuOpen}>
              <SheetContent title={tx("Menu")} hideTitle>
                <nav aria-label={tx("Main")}>
                  <ul className="m-0 list-none border-t-[1.5px] border-rule-strong p-0">
                    {NAV.map(({ to, label, end }) => (
                      <li key={to} className="border-b border-rule">
                        <NavLink
                          to={to}
                          end={end}
                          aria-label={countLabel(label, to, active)}
                          onClick={() => setMenuOpen(false)}
                          className="group t-row -mx-4 flex items-center gap-4 px-4 py-6 hover:bg-surface"
                        >
                          {({ isActive }) => (
                            <>
                              {isActive ? <span className="size-2 shrink-0 rounded-full bg-accent" aria-hidden /> : null}
                              <span className="flex-1">
                                {label}
                                {to === "/jobs" && active > 0 ? <span className="tabular" aria-hidden> {active}</span> : null}
                              </span>
                              <IconCircle icon="arrow-right" />
                            </>
                          )}
                        </NavLink>
                      </li>
                    ))}
                  </ul>
                </nav>
              </SheetContent>
            </Sheet>
          </>
        )}
      </div>
    </header>
  );
}
