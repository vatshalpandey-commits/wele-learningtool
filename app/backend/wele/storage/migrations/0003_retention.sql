-- 0003_retention: indexes for the daily retention sweep and the hot lookups (ADR-0024, audit ARCH-05).
-- No table or column changes.

CREATE INDEX IF NOT EXISTS ix_job_events_created ON job_events (created_at);
CREATE INDEX IF NOT EXISTS ix_network_events_created ON network_events (created_at);
CREATE INDEX IF NOT EXISTS ix_qa_turns_status_created ON qa_turns (status, created_at);
CREATE INDEX IF NOT EXISTS ix_intakes_state_updated ON intakes (state, updated_at);
CREATE INDEX IF NOT EXISTS ix_gpu_lease_requests_requested ON gpu_lease_requests (requested_at);
