import { AccordionList, AccordionRow, Button, Rule } from "@/design";
import { tx } from "@/i18n";

const STEPS = [
  { number: "01", get title() { return tx("Add a lecture"); }, get text() { return tx("A recording or a YouTube link."); } },
  { number: "02", get title() { return tx("WeLe listens and reads"); }, text: <>{tx("The speech in")} English, <span lang="hi">हिन्दी</span>, <span lang="ta">தமிழ்</span>{" "}{tx("or")}{" "}<span lang="ml">മലയാളം</span>{tx(", and every slide.")}</> },
  { number: "03", get title() { return tx("Ask anything"); }, get text() { return tx("Every answer shows the moment it comes from."); } },
];

/** The first thing a new learner sees: what WeLe does, in three steps, and one button to begin (AUDIT_AND_UI_BLUEPRINT 6.1). */
export function FirstRun({ onAdd }: { onAdd: () => void }) {
  return (
    <section aria-labelledby="first-run">
      <Rule strong />
      <h2 id="first-run" className="t-title py-6">{tx("Your first lecture is three steps away")}</h2>
      <AccordionList ordered className="border-t border-rule">
        {STEPS.map((step) => (
          <AccordionRow key={step.number} label={step.title} title={step.title} meta={step.text} lead={<span className="t-small tabular block w-8">{step.number}</span>} leadWidth={32} />
        ))}
      </AccordionList>
      <div className="mt-8 flex flex-col items-start gap-4">
        <Button onClick={onAdd}>{tx("Add lectures")}</Button>
        <p className="t-small">{tx("Drop lecture videos here or paste a YouTube link")}</p>
      </div>
    </section>
  );
}
