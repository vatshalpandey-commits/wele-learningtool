import { lazy, useEffect } from "react";
import { Route, Routes, useParams } from "react-router-dom";
import { Toaster } from "sonner";
import type * as React from "react";
import { TooltipProvider, buttonClass } from "@/design";
import { AppShell } from "@/shell/AppShell";
import { Library } from "@/features/library";
import { NotFound } from "@/shell/NotFound";
import { SetupWizard } from "@/features/setup"; // the shell needs it on every screen (first-run check)
import { useSettings } from "@/api/hooks";
import { setLocale, useLocale } from "@/i18n";

// The home screen loads with the app; every other screen is fetched when it is first opened.
const Player = lazy(() => import("@/features/lecture").then((m) => ({ default: m.Player })));
const JobsPage = lazy(() => import("@/features/activity").then((m) => ({ default: m.JobsPage })));
const SettingsPage = lazy(() => import("@/features/settings").then((m) => ({ default: m.SettingsPage })));
const StoragePage = lazy(() => import("@/features/storage").then((m) => ({ default: m.StoragePage })));
const BundlesPage = lazy(() => import("@/features/share").then((m) => ({ default: m.BundlesPage })));

const TOAST_COLOURS = {
  "--normal-bg": "var(--canvas)", "--normal-border": "var(--ink)", "--normal-text": "var(--ink)", "--border-radius": "10px",
} as React.CSSProperties;
const NO_SHADOW: React.CSSProperties = { boxShadow: "none" };
const TOAST_ACTION = buttonClass("text", "sm", "!bg-transparent !text-ink");

/** The lecture screen, mounted afresh for each lecture (C1): opening another lecture from a citation resets all its state. */
export function LectureRoute() {
  const { videoId = "" } = useParams();
  return <Player key={videoId} videoId={videoId} />;
}

/** ADR-0028: the saved interface language (null follows the browser), applied as soon as the settings load. */
function useInterfaceLanguage(): string {
  const settings = useSettings();
  const saved = settings.data?.ui_locale;
  useEffect(() => { if (settings.data) setLocale(saved ?? null); }, [settings.data, saved]);
  return useLocale();
}

export function App() {
  const locale = useInterfaceLanguage();
  return (
    <TooltipProvider>
      <Routes key={locale /* every screen is drawn again in the new language */}>
        <Route element={<AppShell />}>
          <Route index element={<Library />} />
          <Route path="jobs" element={<JobsPage />} />
          <Route path="videos/:videoId" element={<LectureRoute />} />
          <Route path="settings" element={<SettingsPage />} />
          <Route path="storage" element={<StoragePage />} />
          <Route path="bundles" element={<BundlesPage />} />
          <Route path="setup" element={<SetupWizard />} />
          <Route path="*" element={<NotFound />} />
        </Route>
      </Routes>
      {/* Messages stay twice as long as the default, and each has a close button: four seconds is too short for many readers.
          AUDIT_AND_UI_BLUEPRINT 5.6.10: bottom left, no rich colours; canvas, a 1 px ink border, 10 px radius, small ink text,
          an error marked by a 2 px danger rule, the action a text button. Sonner's own layout and spacing are kept (the
          blueprint gives none); its stylesheet's shadow is turned off on each toast. */}
      <Toaster position="bottom-left" closeButton duration={8000} style={TOAST_COLOURS}
        toastOptions={{ style: NO_SHADOW, classNames: { toast: "t-small !text-sm", error: "!border-s-2 !border-s-danger", actionButton: TOAST_ACTION } }} />
    </TooltipProvider>
  );
}
