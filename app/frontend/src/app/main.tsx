import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import { App } from "./App";
import { applyTheme, readPref, type Theme } from "@/lib/prefs";
import "@/design/tokens.css";
import "@/design/base.css";

applyTheme(readPref<Theme>("theme", "system"));
window.matchMedia?.("(prefers-color-scheme: dark)").addEventListener("change", () => applyTheme(readPref<Theme>("theme", "system")));

const queryClient = new QueryClient({
  defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false, staleTime: 15_000 } },
});

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <App />
      </BrowserRouter>
    </QueryClientProvider>
  </StrictMode>,
);
