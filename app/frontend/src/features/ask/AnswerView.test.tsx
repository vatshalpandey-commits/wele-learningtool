import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { Answer, AnswerSentence } from "@/contracts/_generated";
import { AnswerView, followUpQuestion, groupSentences } from "./AnswerView";

describe("answers", () => {
  const s = (form?: AnswerSentence["form"]): AnswerSentence => ({ text: "t", text_en: null, citations: [], form });
  it("groups consecutive items and steps into lists, and old answers without form stay text", () => {
    expect(groupSentences([s(), s("step"), s("step"), s("item"), s(undefined)]).map((g) => [g.form, g.sentences.length]))
      .toEqual([["text", 1], ["step", 2], ["item", 1], ["text", 1]]);
  });

  it("follow-ups are questions about the question that was asked", () => {
    expect(followUpQuestion("simpler", "What is a gradient?")).toBe("Explain this more simply, for someone new to the topic: What is a gradient");
    expect(followUpQuestion("elsewhere", "dropout")).toContain("Which of my lectures also cover this");
  });
});

describe("M11: a finished answer is read out once", () => {
  it("is not a live region itself", () => {
    const answer: Answer = { language: "en", script: "Latn", translated: false, insufficient_evidence: false, low_confidence: false, suggestions: [],
      sentences: [{ text: "It is the chain rule.", text_en: null, citations: [] }] };
    render(<AnswerView answer={answer} handlers={{ onCitation: vi.fn() }} />);
    expect(screen.getByTestId("answer-final")).not.toHaveAttribute("aria-live");
  });
});
