import { useEffect, useState } from "react";
import { useLocation } from "react-router-dom";
import { N, tx } from "@/i18n";

const PAGE_NAMES: Record<string, string> = { "/": N("Learn"), "/jobs": N("Activity"), "/bundles": N("Share"), "/storage": N("Storage"), "/settings": N("Settings"), "/setup": N("Set up WeLe") };

export function pageName(pathname: string): string {
  if (pathname.startsWith("/videos/")) return N("Lecture");
  return PAGE_NAMES[pathname] ?? N("Page not found");
}

/**
 * A single-page app changes screens without loading a page, so nothing tells a screen-reader user that anything happened.
 * On every route change this sets the document title, announces the screen's name and moves focus to the top of the
 * content (WCAG 2.4.2, 4.1.3). The player replaces the generic "Lecture" title with the video's own.
 */
export function RouteAnnouncer() {
  const { pathname } = useLocation();
  const name = tx(pageName(pathname)); // pageName gives the English key
  const [first, setFirst] = useState(true);
  useEffect(() => {
    document.title = `${name} · WeLe`;
    if (first) { setFirst(false); return; } // on the first load the browser's own focus order is right
    document.getElementById("main")?.focus({ preventScroll: true });
  }, [pathname, name]); // eslint-disable-line react-hooks/exhaustive-deps
  return <p className="sr-only" role="status" aria-live="polite" data-testid="route-announcer">{name}</p>;
}
