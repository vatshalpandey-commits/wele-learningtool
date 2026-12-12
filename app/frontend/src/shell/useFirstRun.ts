import { useEffect } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { useSetupStatus } from "@/api/hooks";
import { setupDismissed } from "@/features/setup";

/** The first-run wizard opens by itself while setup is not complete (once per browser session). */
export function useFirstRun() {
  const location = useLocation();
  const navigate = useNavigate();
  const onSetup = location.pathname.startsWith("/setup");
  const { data } = useSetupStatus(!onSetup && !setupDismissed());
  useEffect(() => {
    if (data && !data.setup_complete && !onSetup && !setupDismissed()) navigate("/setup", { replace: true });
  }, [data, onSetup, navigate]);
}
