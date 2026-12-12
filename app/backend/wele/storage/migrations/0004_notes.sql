-- 0004_notes: notes and resume positions live with the library, not in one browser (ADR-0025).
-- Deleting a lecture deletes its notes. Notes travel in a bundle only when the user ticks "Include my notes".

CREATE TABLE video_notes (
    note_id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES videos (video_id) ON DELETE CASCADE,
    t_seconds REAL NOT NULL CHECK (t_seconds >= 0),
    text TEXT NOT NULL CHECK (length(text) <= 2000),  -- may be empty when the note is only a quote
    quote TEXT CHECK (quote IS NULL OR length(quote) <= 2000),  -- transcript text the learner quoted (ADR-0018)
    thumb TEXT CHECK (thumb IS NULL OR length(thumb) <= 300),  -- the slide on screen, as its thumbnail URL
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX ix_video_notes_video ON video_notes (video_id, t_seconds);

ALTER TABLE videos ADD COLUMN resume_s REAL;
ALTER TABLE videos ADD COLUMN resume_at TEXT;
