import { N, translated, tx } from "@/i18n";
/** Questions a learner can ask with one click (ADR-0016, ADR-0018). They are asked as they are. */

/** Questions a learner can ask about any lecture with one click (ADR-0016). `atNow` ones are about the moment on screen. */
export const VIDEO_STARTERS: { label: string; question: string; atNow?: boolean }[] = [
  { get label() { return tx("Summarise this lecture"); }, get question() { return tx("Summarise this lecture in a few sentences."); } },
  { get label() { return tx("Key ideas"); }, get question() { return tx("What are the key ideas of this lecture?"); } },
  { get label() { return tx("Explain this moment"); }, get question() { return tx("Explain what is being taught at this moment, step by step."); }, atNow: true },
  { get label() { return tx("Explain it simply"); }, get question() { return tx("Explain the main idea of this lecture simply, for someone new to the topic."); } },
  { get label() { return tx("Quiz me"); }, get question() { return tx("Ask me five revision questions about this lecture, and give the answer after each one."); } },
];
export const LIBRARY_PANEL_STARTERS: { label: string; question: string }[] = [
  { get label() { return tx("What do my lectures cover?"); }, get question() { return tx("What topics do my lectures cover?"); } },
  { get label() { return tx("Revision questions"); }, get question() { return tx("Give me five revision questions from my lectures, and give the answer after each one."); } },
];

/** Questions that work on any library, to show a newcomer what can be asked. They are asked as they are. */
export const LIBRARY_STARTERS: string[] = translated([
  N("What topics do my lectures cover?"),
  N("Give me five revision questions from my lectures"),
  N("Which lecture explains the hardest idea, and where?"),
]);
