import { useVideoMap } from "@/features/library";
import { useAddLectures } from "@/features/uploads";
import { Button, EmptyState, PageIntro, SplitLayout } from "@/design";
import { GraphicsCardLine } from "./GraphicsCardLine";
import { JobTracker } from "./JobTracker";
import { tx } from "@/i18n";

/** Activity (`/jobs`, AUDIT_AND_UI_BLUEPRINT 6.4): what WeLe is working on, and the graphics card. */
export function JobsPage() {
  const videos = useVideoMap();
  const { setAddOpen } = useAddLectures();
  const add = <Button onClick={() => setAddOpen(true)}>{tx("Add lectures")}</Button>;
  const context = (
    <div className="flex flex-col gap-12">
      <PageIntro eyebrow={tx("Activity")} title={<>{tx("What WeLe is")}{" "}<em>{tx("working on.")}</em></>} lead={tx("A lecture is ready to study when its four steps are done.")} action={add} />
      <GraphicsCardLine />
    </div>
  );
  return (
    <div className="page pt-8 lg:pt-16">
      <SplitLayout variant="A" context={context}>
        <JobTracker
          videos={videos}
          clearable
          empty={<EmptyState title={tx("Nothing is in progress")} text={tx("Lectures you add show their progress here.")} action={<Button variant="secondary" onClick={() => setAddOpen(true)}>{tx("Add lectures")}</Button>} />}
        />
      </SplitLayout>
    </div>
  );
}
