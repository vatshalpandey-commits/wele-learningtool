import { Suspense } from "react";
import { Outlet, useLocation } from "react-router-dom";
import { useJobs } from "@/api/hooks";
import { AddLecturesProvider, AddVideosSheet, useAddLectures } from "@/features/uploads";
import { PageIntroSkeleton, buttonClass } from "@/design";
import { Footer } from "./Footer";
import { RouteAnnouncer } from "./RouteAnnouncer";
import { ScreenBoundary } from "./ScreenBoundary";
import { ShellProvider, useShell } from "./ShellContext";
import { ShortcutsDialog } from "./ShortcutsDialog";
import { SignedOut, useSignedOut } from "./SignedOut";
import { TopBar } from "./TopBar";
import { useFirstRun } from "./useFirstRun";
import { useGlobalKeys } from "./useGlobalKeys";
import { tx } from "@/i18n";

function useActiveJobs(): number {
  const { data } = useJobs();
  return (data?.items ?? []).filter((j) => j.status === "queued" || j.status === "running" || j.status === "awaiting_input").length;
}

function Frame() {
  useGlobalKeys();
  useFirstRun();
  const active = useActiveJobs();
  const { pathname } = useLocation();
  const { setHelpOpen } = useShell();
  const { setAddOpen } = useAddLectures();
  const signedOut = useSignedOut();
  if (signedOut) return <SignedOut />;
  const lecture = pathname.startsWith("/videos/");
  return (
    <div className="flex min-h-screen flex-col">
      <a href="#main" className={buttonClass("primary", "sm", "sr-only focus:not-sr-only focus:fixed focus:top-4 focus:left-4 focus:z-50")}>{tx("Skip to content")}</a>
      <TopBar active={active} onAdd={() => setAddOpen(true)} minimal={pathname.startsWith("/setup")} />
      <RouteAnnouncer />
      {/* At least the window under the bar: the footer starts below the fold, so content arriving never pushes it (layout shift) */}
      <main id="main" tabIndex={-1} className="flex min-h-[calc(100dvh-var(--bar-h))] flex-1 flex-col outline-none">
        <ScreenBoundary resetKey={pathname}>
          <Suspense fallback={<div className="page pt-16"><p className="sr-only" role="status">{tx("Loading...")}</p><PageIntroSkeleton /></div>}>
            <Outlet />
          </Suspense>
        </ScreenBoundary>
      </main>
      {lecture ? null : <Footer onShortcuts={() => setHelpOpen(true)} />}
      <AddVideosSheet />
      <ShortcutsDialog />
    </div>
  );
}

export function AppShell() {
  return (
    <ShellProvider>
      <AddLecturesProvider>
        <Frame />
      </AddLecturesProvider>
    </ShellProvider>
  );
}
