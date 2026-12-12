import { tx } from "@/i18n";
/**
 * While files are dragged over the window (AUDIT_AND_UI_BLUEPRINT 6.1, 6.10): the window at 96 % canvas and, centred, a
 * 1.5 px dashed ink rectangle that says what can be dropped.
 */
export function DropTarget() {
  return (
    <div className="pointer-events-none fixed inset-0 z-[60] flex items-center justify-center bg-canvas/96 p-6" data-testid="drop-target" aria-hidden>
      <div className="w-full max-w-xl rounded-lg border-[1.5px] border-dashed border-ink p-12">
        <p className="t-title">{tx("Drop to add these lectures")}</p>
        <ul className="t-small m-0 mt-4 flex list-none flex-col gap-1 p-0">
          <li>{tx("Lecture videos: MP4, MKV, MOV, WEBM, AVI and more")}</li>
          <li>{tx("A share file from another WeLe (.welepack)")}</li>
          <li>{tx("A YouTube link, dragged from the browser")}</li>
        </ul>
      </div>
    </div>
  );
}
