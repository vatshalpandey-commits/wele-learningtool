import { createContext, useContext, useMemo, useState, type ReactNode } from "react";
import { UploadQueue } from "./queue";

interface AddLectures {
  /** The upload queue: one per tab, so uploads keep going while the learner moves between screens. */
  uploads: UploadQueue;
  /** Whether the "Add lectures" sheet is open. Any screen may open it. */
  addOpen: boolean;
  setAddOpen: (open: boolean) => void;
}

const AddLecturesContext = createContext<AddLectures | null>(null);

export function useAddLectures(): AddLectures {
  const value = useContext(AddLecturesContext);
  if (!value) throw new Error("useAddLectures must be used inside <AddLecturesProvider>");
  return value;
}

/** Mounted once by the shell, around every screen. */
export function AddLecturesProvider({ children }: { children: ReactNode }) {
  const [addOpen, setAddOpen] = useState(false);
  const uploads = useMemo(() => new UploadQueue(), []);
  const value = useMemo<AddLectures>(() => ({ uploads, addOpen, setAddOpen }), [uploads, addOpen]);
  return <AddLecturesContext.Provider value={value}>{children}</AddLecturesContext.Provider>;
}
