import { useGpu } from "@/api/hooks";
import { Details, Notice, StatusDot } from "@/design";
import { tx } from "@/i18n";

/**
 * What the graphics card is doing, in plain words (AUDIT_AND_UI_BLUEPRINT 6.4): one status line; a warning when it is
 * slowed down; its name, memory and temperature behind "Details".
 */
export function GraphicsCardLine() {
  const { data } = useGpu();
  if (!data) return null;
  const holder = data.lease.holder_kind;
  const state = holder === "api" ? tx("answering") : holder ? tx("getting a lecture ready") : tx("free");
  const detail = `${data.name}: ${tx("{used} of {total} MB in use", { used: data.vram_used_mb, total: data.vram_total_mb })}${data.temperature_c != null ? `, ${Math.round(data.temperature_c)} °C` : ""}`;
  return (
    <div className="flex flex-col gap-3" data-testid="graphics-card">
      <div role="status"><StatusDot tone={holder ? "working" : "done"}>{tx("Graphics card: {state}", { state })}</StatusDot></div>
      {data.throttled ? <Notice tone="warning">{tx("The graphics card is slowed down{reasons}. Lectures take longer until it cools.", { reasons: data.throttle_reasons.length ? `: ${data.throttle_reasons.join(", ")}` : "" })}</Notice> : null}
      <Details>{detail}</Details>
    </div>
  );
}
