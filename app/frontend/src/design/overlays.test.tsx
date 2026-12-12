import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import {
  Button, ConfirmDialog, Dialog, DialogContent, DialogTrigger, Menu, MenuContent, MenuItem, MenuRadioGroup, MenuRadioItem, MenuTrigger, Sheet,
  SheetContent, SheetTrigger, Tooltip, TooltipProvider,
} from "@/design";

describe("Dialog", () => {
  it("opens with its title, closes with the X and returns focus to its trigger", async () => {
    render(
      <Dialog>
        <DialogTrigger asChild><Button>Rename</Button></DialogTrigger>
        <DialogContent title="Rename this lecture" description="The new name shows everywhere."><p>body</p></DialogContent>
      </Dialog>,
    );
    const trigger = screen.getByRole("button", { name: "Rename" });
    await userEvent.click(trigger);
    const dialog = screen.getByRole("dialog", { name: "Rename this lecture" });
    expect(dialog).toHaveAccessibleDescription("The new name shows everywhere.");
    expect(dialog).toHaveClass("border-ink", "rounded-lg");
    await userEvent.click(screen.getByRole("button", { name: "Close" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(trigger).toHaveFocus();
  });

  it("closes on Escape", async () => {
    render(<Dialog defaultOpen><DialogContent title="Shortcuts" /></Dialog>);
    await userEvent.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  });
});

describe("ConfirmDialog", () => {
  function Confirm({ onConfirm }: { onConfirm: () => void }) {
    const [open, setOpen] = useState(true);
    return <ConfirmDialog open={open} onOpenChange={setOpen} title="Delete this lecture?" confirm="Delete" onConfirm={onConfirm} />;
  }

  it("names the action, offers Keep it, and runs the action", async () => {
    const onConfirm = vi.fn();
    render(<Confirm onConfirm={onConfirm} />);
    expect(screen.getByRole("dialog", { name: "Delete this lecture?" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Delete" })).toHaveClass("bg-danger");
    await userEvent.click(screen.getByRole("button", { name: "Delete" }));
    expect(onConfirm).toHaveBeenCalledOnce();
    await userEvent.click(screen.getByRole("button", { name: "Keep it" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  });

  it("disables the action while busy", () => {
    render(<ConfirmDialog open onOpenChange={() => {}} title="Delete 3 lectures?" confirm="Delete" onConfirm={() => {}} busy />);
    expect(screen.getByRole("button", { name: "Delete" })).toBeDisabled();
  });
});

describe("Sheet", () => {
  it("is a dialog at the edge with a strong rule", async () => {
    render(
      <Sheet>
        <SheetTrigger asChild><Button>Add lectures</Button></SheetTrigger>
        <SheetContent title="Add lectures"><p>drop here</p></SheetContent>
      </Sheet>,
    );
    await userEvent.click(screen.getByRole("button", { name: "Add lectures" }));
    const sheet = screen.getByRole("dialog", { name: "Add lectures" });
    expect(sheet).toHaveClass("sm:border-s-[1.5px]", "border-rule-strong");
    expect(sheet.className).not.toMatch(/rounded/);
  });

  it("can keep its title for screen readers only", () => {
    render(<Sheet open><SheetContent title="Menu" hideTitle><a href="/">Learn</a></SheetContent></Sheet>);
    expect(screen.getByRole("dialog", { name: "Menu" })).toBeInTheDocument();
    expect(screen.getByText("Menu")).toHaveClass("sr-only");
  });
});

describe("Menu", () => {
  it("opens from its trigger and lists items, a destructive one in danger, and radio choices", async () => {
    const onDelete = vi.fn();
    render(
      <Menu>
        <MenuTrigger asChild><Button variant="secondary">Captions</Button></MenuTrigger>
        <MenuContent>
          <MenuRadioGroup value="en">
            <MenuRadioItem value="off">Off</MenuRadioItem>
            <MenuRadioItem value="en">English</MenuRadioItem>
          </MenuRadioGroup>
          <MenuItem destructive onSelect={onDelete}>Delete</MenuItem>
        </MenuContent>
      </Menu>,
    );
    screen.getByRole("button", { name: "Captions" }).focus();
    await userEvent.keyboard("{Enter}");
    expect(screen.getByRole("menu")).toHaveClass("border-ink");
    expect(screen.getByRole("menuitemradio", { name: "English" })).toHaveAttribute("aria-checked", "true");
    const del = screen.getByRole("menuitem", { name: "Delete" });
    expect(del).toHaveClass("text-danger");
    await userEvent.click(del);
    expect(onDelete).toHaveBeenCalledOnce();
  });
});

describe("Tooltip", () => {
  it("shows its content in the label or the preview style", () => {
    render(
      <TooltipProvider>
        <Tooltip content="Play from 12:40" defaultOpen><button type="button">12:40</button></Tooltip>
      </TooltipProvider>,
    );
    expect(screen.getByRole("tooltip")).toHaveTextContent("Play from 12:40");
    const content = document.querySelector("[data-variant]");
    expect(content).toHaveAttribute("data-variant", "label");
    expect(content).toHaveClass("bg-cta");
  });
});

describe("D6: focus goes back to the button that opened an overlay without a trigger", () => {
  function Controlled({ kind }: { kind: "dialog" | "sheet" }) {
    const [open, setOpen] = useState(false);
    return (
      <>
        <Button onClick={() => setOpen(true)}>Open it</Button>
        {kind === "dialog"
          ? <Dialog open={open} onOpenChange={setOpen}><DialogContent title="A dialog" /></Dialog>
          : <Sheet open={open} onOpenChange={setOpen}><SheetContent title="A sheet" /></Sheet>}
      </>
    );
  }
  function Mounted() { // the screens mount their dialogs only while they are open
    const [open, setOpen] = useState(false);
    return (
      <>
        <Button onClick={() => setOpen(true)}>Rename</Button>
        {open ? <Dialog open onOpenChange={setOpen}><DialogContent title="Rename this lecture" /></Dialog> : null}
      </>
    );
  }

  it.each(["dialog", "sheet"] as const)("a controlled %s", async (kind) => {
    render(<Controlled kind={kind} />);
    const button = screen.getByRole("button", { name: "Open it" });
    await userEvent.click(button);
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    await userEvent.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    await waitFor(() => expect(button).toHaveFocus());
  });

  it("a dialog mounted only while open", async () => {
    render(<Mounted />);
    const button = screen.getByRole("button", { name: "Rename" });
    await userEvent.click(button);
    await userEvent.click(screen.getByRole("button", { name: "Close" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    await waitFor(() => expect(button).toHaveFocus());
  });
});
