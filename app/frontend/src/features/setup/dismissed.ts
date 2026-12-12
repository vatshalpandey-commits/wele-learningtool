/** The first-run wizard opens by itself until it is dismissed for this browser session (I21). */

export const SETUP_DISMISSED = "wele.setup.dismissed";

/** Marks the wizard as seen for this browser session, so it does not open again until the next visit. */
export function dismissSetup() {
  try { sessionStorage.setItem(SETUP_DISMISSED, "1"); } catch { /* private mode */ }
}

export function setupDismissed(): boolean {
  try { return sessionStorage.getItem(SETUP_DISMISSED) === "1"; } catch { return false; }
}
