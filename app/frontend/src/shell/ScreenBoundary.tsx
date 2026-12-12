import { Component, type ErrorInfo, type ReactNode } from "react";
import { Button, PageIntro } from "@/design";
import { tx } from "@/i18n";

/**
 * One broken screen must not take the whole app (and the uploads running in it) down: the error stays inside the content
 * area, and the navigation, the upload sheet and the activity list keep working. It resets when the user goes elsewhere.
 */
export class ScreenBoundary extends Component<{ resetKey: string; children: ReactNode }, { error: Error | null; key: string }> {
  state = { error: null as Error | null, key: this.props.resetKey };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  static getDerivedStateFromProps(props: { resetKey: string }, state: { error: Error | null; key: string }) {
    return props.resetKey === state.key ? null : { error: null, key: props.resetKey };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("A screen failed to render", error, info.componentStack);
  }

  render() {
    if (!this.state.error) return this.props.children;
    return ( // AUDIT_AND_UI_BLUEPRINT 6.9: one column inside the shell, so the navigation and the uploads keep working
      <div className="page" role="alert">
        <div className="max-w-[560px] pt-24">
          <PageIntro
            eyebrow={tx("Something broke")} title={tx("This screen stopped working.")}
            lead={tx("Your lectures, uploads and notes are safe. Reload the page to carry on.")}
            action={<Button onClick={() => window.location.reload()}>{tx("Reload")}</Button>}
          />
        </div>
      </div>
    );
  }
}
