import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { Button, Chip, Field, IconButton, InlineEdit, Input, Kbd, Select, Slider, Switch, Textarea } from "@/design";

describe("Button", () => {
  it("is a button of type button by default and runs its action", async () => {
    const onClick = vi.fn();
    render(<Button onClick={onClick}>Ask</Button>);
    const button = screen.getByRole("button", { name: "Ask" });
    expect(button).toHaveAttribute("type", "button");
    await userEvent.click(button);
    expect(onClick).toHaveBeenCalledOnce();
  });

  it("is disabled and shows the spinner while busy", () => {
    render(<Button busy>Delete</Button>);
    const button = screen.getByRole("button", { name: "Delete" });
    expect(button).toBeDisabled();
    expect(button).toHaveAttribute("aria-busy", "true");
    expect(screen.getByTestId("busy")).toBeInTheDocument();
  });

  it("does not run when disabled", async () => {
    const onClick = vi.fn();
    render(<Button disabled onClick={onClick}>Send</Button>);
    await userEvent.click(screen.getByRole("button", { name: "Send" }));
    expect(onClick).not.toHaveBeenCalled();
  });

  it("styles another element with asChild", () => {
    render(<Button asChild variant="text"><a href="#main">Skip to content</a></Button>);
    const link = screen.getByRole("link", { name: "Skip to content" });
    expect(link).toHaveClass("underline");
    expect(link).not.toHaveAttribute("type");
  });

  it("has one class set per variant", () => {
    render(<><Button>P</Button><Button variant="secondary">S</Button><Button variant="danger">D</Button><Button variant="text" size="sm">T</Button></>);
    expect(screen.getByRole("button", { name: "P" })).toHaveClass("bg-cta", "h-12");
    expect(screen.getByRole("button", { name: "S" })).toHaveClass("border-cta");
    expect(screen.getByRole("button", { name: "D" })).toHaveClass("bg-danger");
    expect(screen.getByRole("button", { name: "T" })).not.toHaveClass("h-9");
  });
});

describe("IconButton", () => {
  it("is named by its label and hides its glyph", () => {
    render(<IconButton icon="plus" label="Open Neural networks 2" />);
    const button = screen.getByRole("button", { name: "Open Neural networks 2" });
    expect(button.querySelector("svg")).toHaveAttribute("aria-hidden", "true");
  });

  it("passes the expanded and pressed states through", () => {
    render(<><IconButton icon="minus" label="Row" aria-expanded /><IconButton icon="captions" label="Captions" aria-pressed /></>);
    expect(screen.getByRole("button", { name: "Row" })).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByRole("button", { name: "Captions" })).toHaveAttribute("aria-pressed", "true");
  });

  it("can be disabled", () => {
    render(<IconButton icon="send" label="Send" disabled />);
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled();
  });
});

describe("Chip", () => {
  it("is a toggle only when active is given", () => {
    render(<><Chip>Quiz me</Chip><Chip active>English</Chip><Chip active={false}>हिन्दी</Chip></>);
    expect(screen.getByRole("button", { name: "Quiz me" })).not.toHaveAttribute("aria-pressed");
    expect(screen.getByRole("button", { name: "English" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: "हिन्दी" })).toHaveAttribute("aria-pressed", "false");
  });
});

describe("Field", () => {
  it("labels its control and links the hint", () => {
    render(<Field label="Your name" hint="As it appears on notes"><Input /></Field>);
    const input = screen.getByLabelText("Your name");
    expect(input).toHaveAccessibleDescription("As it appears on notes");
    expect(input).not.toHaveAttribute("aria-invalid");
  });

  it("marks the control invalid and says why", () => {
    render(<Field label="YouTube link" error="That is not a YouTube link."><Input /></Field>);
    const input = screen.getByLabelText("YouTube link");
    expect(input).toHaveAttribute("aria-invalid", "true");
    expect(input).toHaveAccessibleDescription("That is not a YouTube link.");
  });

  it("can keep the label for screen readers only", () => {
    render(<Field label="Search lectures" hideLabel><Input placeholder="Search" /></Field>);
    expect(screen.getByText("Search lectures")).toHaveClass("sr-only");
    expect(screen.getByRole("textbox", { name: "Search lectures" })).toBeInTheDocument();
  });

  it("has the hero variant, a select and a textarea", () => {
    render(
      <>
        <Input aria-label="Ask" variant="hero" />
        <Select aria-label="Speed" size="sm"><option>1×</option></Select>
        <Textarea aria-label="Note" disabled />
      </>,
    );
    expect(screen.getByRole("textbox", { name: "Ask" })).toHaveClass("h-16", "border-b-[1.5px]");
    expect(screen.getByRole("combobox", { name: "Speed" })).toHaveClass("h-9");
    expect(screen.getByRole("textbox", { name: "Note" })).toBeDisabled();
  });
});

describe("Switch and Slider", () => {
  it("switch toggles its checked state", async () => {
    const onChange = vi.fn();
    render(<Switch aria-label="Offer a check" onCheckedChange={onChange} />);
    const sw = screen.getByRole("switch", { name: "Offer a check" });
    expect(sw).toHaveAttribute("aria-checked", "false");
    await userEvent.click(sw);
    expect(sw).toHaveAttribute("aria-checked", "true");
    expect(onChange).toHaveBeenCalledWith(true);
  });

  it("slider exposes its value and moves with the arrow keys", async () => {
    const onChange = vi.fn();
    render(<Slider label="Volume" defaultValue={[50]} max={100} step={10} onValueChange={onChange} />);
    const thumb = screen.getByRole("slider", { name: "Volume" });
    expect(thumb).toHaveAttribute("aria-valuenow", "50");
    thumb.focus();
    await userEvent.keyboard("{ArrowRight}");
    expect(onChange).toHaveBeenCalledWith([60]);
  });
});

describe("Kbd", () => {
  it("renders a kbd element", () => {
    render(<Kbd>?</Kbd>);
    expect(screen.getByText("?").tagName).toBe("KBD");
  });
});

describe("InlineEdit", () => {
  it("saves on Enter and cancels on Escape", async () => {
    const onSave = vi.fn();
    render(<InlineEdit value="lec_04_final" label="Lecture title" onSave={onSave} />);
    await userEvent.click(screen.getByRole("button", { name: "Lecture title: lec_04_final. Click to change" }));
    const input = screen.getByRole("textbox", { name: "Lecture title" });
    await userEvent.clear(input);
    await userEvent.type(input, "Thermodynamics{Enter}");
    expect(onSave).toHaveBeenCalledWith("Thermodynamics");

    await userEvent.click(screen.getByRole("button", { name: /Click to change/ }));
    await userEvent.type(screen.getByRole("textbox", { name: "Lecture title" }), "x{Escape}");
    expect(onSave).toHaveBeenCalledOnce();
    expect(screen.queryByRole("textbox")).not.toBeInTheDocument();
  });

  it("names its save and cancel buttons", async () => {
    render(<InlineEdit value="A" label="Title" onSave={() => {}} startEditing />);
    expect(screen.getByRole("button", { name: "Save" })).toHaveAttribute("type", "submit");
    expect(screen.getByRole("button", { name: "Cancel" })).toBeInTheDocument();
  });
});
