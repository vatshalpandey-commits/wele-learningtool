import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import {
  Button, Details, EmptyState, Eyebrow, LectureRowSkeleton, Notice, PageIntro, Progress, Rule, Skeleton, SplitLayout, StatusDot,
} from "@/design";

describe("Eyebrow", () => {
  it("has a dot unless told not to", () => {
    const { rerender } = render(<Eyebrow>Learn</Eyebrow>);
    expect(screen.getByTestId("eyebrow-dot")).toHaveAttribute("aria-hidden", "true");
    rerender(<Eyebrow dot={false}>Continue</Eyebrow>);
    expect(screen.queryByTestId("eyebrow-dot")).not.toBeInTheDocument();
  });
});

describe("StatusDot", () => {
  it("always carries its words, and its tone", () => {
    render(<StatusDot tone="working">Listening to the speech · 40%</StatusDot>);
    const status = screen.getByText("Listening to the speech · 40%");
    expect(status).toHaveAttribute("data-tone", "working");
  });
});

describe("Rule", () => {
  it("is decorative and has a strong variant", () => {
    const { container } = render(<><Rule /><Rule strong /></>);
    const rules = container.querySelectorAll("hr");
    expect(rules[0]).toHaveAttribute("aria-hidden", "true");
    expect(rules[0]).not.toHaveAttribute("data-strong");
    expect(rules[1]).toHaveAttribute("data-strong", "true");
  });
});

describe("Progress", () => {
  it("reports its value and shows the number in text", () => {
    render(<Progress value={0.4} label="Getting ready" />);
    expect(screen.getByRole("progressbar", { name: "Getting ready" })).toHaveAttribute("aria-valuenow", "40");
    expect(screen.getByText("40%")).toBeInTheDocument();
  });

  it("clamps out-of-range values", () => {
    render(<Progress value={3} label="Upload" showValue={false} />);
    expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "100");
    expect(screen.queryByText("100%")).not.toBeInTheDocument();
  });
});

describe("PageIntro", () => {
  it("has one h1 with the key phrase, the lead and the actions", () => {
    render(
      <PageIntro
        eyebrow="Learn" display title={<>What do you want to <em>understand today?</em></>}
        lead="Ask in English, हिन्दी, தமிழ் or മലയാളം." action={<Button>Ask</Button>} secondary={<Button variant="text">Past questions</Button>}
      />,
    );
    const h1 = screen.getByRole("heading", { level: 1 });
    expect(h1).toHaveClass("t-display");
    expect(h1.querySelector("em")).toHaveTextContent("understand today?");
    expect(screen.getByTestId("page-header")).toHaveTextContent("Learn");
    expect(screen.getAllByRole("button")).toHaveLength(2);
  });

  it("uses the page size by default", () => {
    render(<PageIntro title="Settings" />);
    expect(screen.getByRole("heading", { level: 1 })).toHaveClass("t-page");
  });
});

describe("EmptyState", () => {
  it("is a heading, a sentence and a button", () => {
    render(<EmptyState title="No notes yet" text="Write what you want to remember." action={<Button>Add lectures</Button>} />);
    const empty = screen.getByTestId("empty-state");
    expect(empty.querySelector("h2")).toHaveTextContent("No notes yet");
    expect(empty.querySelector("svg, img")).toBeNull();
  });
});

describe("Notice", () => {
  it("is an alert for danger and a status otherwise", () => {
    render(<><Notice tone="danger">This note was not saved.</Notice><Notice tone="warning">Storage is nearly full.</Notice></>);
    expect(screen.getByRole("alert")).toHaveTextContent("This note was not saved.");
    expect(screen.getByRole("status")).toHaveTextContent("Storage is nearly full.");
  });
});

describe("Details", () => {
  it("shows the code inside a closed disclosure, and nothing without content", () => {
    const { container, rerender } = render(<Details code="E_LEASE_TIMEOUT" />);
    expect(container.querySelector("details")).not.toHaveAttribute("open");
    expect(screen.getByText("E_LEASE_TIMEOUT")).toBeInTheDocument();
    rerender(<Details />);
    expect(container.querySelector("details")).toBeNull();
  });
});

describe("SplitLayout", () => {
  it("puts the context before the work in the source, for both variants", () => {
    const { container, rerender } = render(<SplitLayout context={<p>ctx</p>}><p>work</p></SplitLayout>);
    let columns = container.querySelectorAll("[data-column]");
    expect([...columns].map((c) => c.getAttribute("data-column"))).toEqual(["context", "work"]);
    expect(columns[0]).toHaveClass("lg:col-span-5");
    rerender(<SplitLayout variant="B" context={<p>ask</p>}><p>lecture</p></SplitLayout>);
    columns = container.querySelectorAll("[data-column]");
    expect(columns[1]).toHaveClass("lg:col-span-7", "lg:order-1");
  });
});

describe("Skeleton", () => {
  it("is hidden from screen readers", () => {
    render(<><Skeleton /><LectureRowSkeleton /></>);
    expect(screen.getByTestId("lecture-row-skeleton")).toHaveAttribute("aria-hidden", "true");
  });
});
