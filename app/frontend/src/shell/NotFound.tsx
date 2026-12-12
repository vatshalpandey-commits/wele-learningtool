import { Link } from "react-router-dom";
import { PageIntro, buttonClass } from "@/design";
import { tx } from "@/i18n";

/** An address with no screen (the route "*", AUDIT_AND_UI_BLUEPRINT 6.9): one column inside the shell. */
export function NotFound() {
  return (
    <div className="page">
      <div className="max-w-[560px] pt-24">
        <PageIntro eyebrow={tx("Not found")} title={tx("There is nothing at this address.")} action={<Link to="/" className={buttonClass("primary")}>{tx("Back to your lectures")}</Link>} />
      </div>
    </div>
  );
}
