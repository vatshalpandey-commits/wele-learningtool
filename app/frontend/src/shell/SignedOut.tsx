import { useEffect, useState } from "react";
import { SIGNED_OUT_EVENT } from "@/api/client";
import { Button, PageIntro } from "@/design";
import { tx } from "@/i18n";

/**
 * Shown in place of the whole app when the API answers 401 (ADR-0017, AUDIT_AND_UI_BLUEPRINT 6.9). There is no password to
 * type: the tray icon (or `wele open`) opens a single-use link that signs this browser in, so the screen only has to say
 * that. No top bar.
 */
export function SignedOut() {
  return (
    <main className="page" role="alert" data-testid="signed-out">
      <div className="max-w-[560px] pt-24">
        <PageIntro
          display eyebrow={tx("Signed out")} title={<>{tx("This browser is")}{" "}<em>{tx("not signed in.")}</em></>}
          lead={<>{tx("WeLe only shows your lectures to you. Click the WeLe icon near the clock and choose")}{" "}<strong>{tx("Open WeLe")}</strong>{". "}{tx("You do this once per browser; there is no password.")}</>}
        />
        <p className="t-small mt-3">{tx("No tray icon? Run")}{" "}<code className="t-mono text-ink">{tx("wele open")}</code>{" "}{tx("in a terminal.")}</p>
        <div className="mt-8"><Button onClick={() => window.location.reload()}>{tx("I've done that, try again")}</Button></div>
      </div>
    </main>
  );
}

/** True once any request has answered 401 (ADR-0017). */
export function useSignedOut(): boolean {
  const [signedOut, setSignedOut] = useState(false);
  useEffect(() => {
    const on = () => setSignedOut(true);
    window.addEventListener(SIGNED_OUT_EVENT, on);
    return () => window.removeEventListener(SIGNED_OUT_EVENT, on);
  }, []);
  return signedOut;
}
