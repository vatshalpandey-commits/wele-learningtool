-- 0002_quiz: quiz cards that cite the lecture and come back for review (ADR-0019).
-- Deleting a lecture deletes its quizzes and cards. Cards do not travel in bundles.

CREATE TABLE quizzes (
    quiz_id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES videos (video_id) ON DELETE CASCADE,
    count INTEGER NOT NULL CHECK (count BETWEEN 1 AND 10),
    around_s REAL,
    status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'completed', 'failed')),
    error_code TEXT,
    error_message TEXT,
    model_ref TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    finished_at TEXT
);
CREATE INDEX ix_quizzes_video ON quizzes (video_id);

CREATE TABLE quiz_cards (
    card_id TEXT PRIMARY KEY,
    quiz_id TEXT NOT NULL REFERENCES quizzes (quiz_id) ON DELETE CASCADE,
    video_id TEXT NOT NULL REFERENCES videos (video_id) ON DELETE CASCADE,
    language TEXT NOT NULL CHECK (language IN ('en', 'hi', 'ta', 'ml')),
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    citation TEXT NOT NULL CHECK (json_valid(citation)),
    step INTEGER NOT NULL DEFAULT 0 CHECK (step BETWEEN 0 AND 3),
    due_at TEXT,
    last_result TEXT CHECK (last_result IN ('got_it', 'not_yet')),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    reviewed_at TEXT
);
CREATE INDEX ix_quiz_cards_due ON quiz_cards (due_at);
CREATE INDEX ix_quiz_cards_video ON quiz_cards (video_id);
