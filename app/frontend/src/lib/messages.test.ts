import { describe, expect, it } from "vitest";
import { ERROR_MESSAGES, messageFor } from "./messages";

describe("one sentence per error code (P-6)", () => {
  it("never shows a raw code, and every API and pipeline code has a sentence", () => {
    for (const code of ["E_VALIDATION", "E_UNAUTHORIZED", "E_NOT_FOUND", "E_CONFLICT", "E_NOT_READY", "E_DISK_FULL", "E_SERVICE_UNAVAILABLE",
      "E_INTERNAL", "E_PROBE_FAILED", "E_GPU_OOM", "E_LEASE_TIMEOUT", "E_MODEL_LOAD", "E_OLLAMA_UNAVAILABLE", "E_CANCELLED", "E_BUNDLE_INVALID",
      "E_INSUFFICIENT_EVIDENCE", "E_YT_UNAVAILABLE", "E_NO_SPEECH"]) {
      expect(ERROR_MESSAGES[code], code).toBeTruthy();
      expect(ERROR_MESSAGES[code]).not.toMatch(/E_[A-Z]/);
      expect(ERROR_MESSAGES[code]).not.toMatch(/!|\bjust\b|\bsimply\b|GPU/);
    }
    expect(messageFor("E_SOMETHING_NEW", "Fallback.")).toBe("Fallback.");
  });
});
