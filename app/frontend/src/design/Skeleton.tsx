/** Placeholders with the shape of what they stand in for (AUDIT_AND_UI_BLUEPRINT 5.6.7, 5.6.10). Hidden from screen readers. */
import type * as React from "react";
import { cn } from "@/lib/utils";

export function Skeleton({ className, style }: { className?: string; style?: React.CSSProperties }) {
  return <div className={cn("rounded-sm bg-surface motion-safe:animate-pulse", className)} style={style} aria-hidden />;
}

/** A lecture row: a 96 × 54 thumbnail block and two lines. */
export function LectureRowSkeleton() {
  return (
    <div className="flex items-center gap-4 border-b border-rule py-6 lg:py-7" aria-hidden data-testid="lecture-row-skeleton">
      <Skeleton className="h-[54px] w-24 shrink-0" />
      <div className="flex flex-1 flex-col gap-2"><Skeleton className="h-4 w-3/4" /><Skeleton className="h-4 w-1/3" /></div>
    </div>
  );
}

export function TranscriptSkeleton({ rows = 6 }: { rows?: number }) {
  return (
    <div className="flex flex-col gap-3" aria-hidden>
      {Array.from({ length: rows }, (_, i) => (
        <div key={i} className="flex gap-4">
          <Skeleton className="h-4 w-12" />
          <Skeleton className="h-4 flex-1" style={{ maxWidth: `${60 + ((i * 37) % 35)}%` }} />
        </div>
      ))}
    </div>
  );
}

export function VideoSkeleton() {
  return <Skeleton className="aspect-video w-full" />;
}

/** The route-loading placeholder: the three lines of a page intro. */
export function PageIntroSkeleton() {
  return (
    <div className="flex flex-col gap-6" aria-hidden>
      <Skeleton className="h-3 w-24" /><Skeleton className="h-10 w-2/3" /><Skeleton className="h-4 w-1/2" />
    </div>
  );
}
