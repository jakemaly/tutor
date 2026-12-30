BEGIN;
CREATE TABLE IF NOT EXISTS chat_turns (
    owner text NOT NULL,
    request_id text NOT NULL,
    thread_id uuid NOT NULL REFERENCES tutor_threads(id) ON DELETE CASCADE,
    fingerprint text NOT NULL,
    status text NOT NULL CHECK (status IN ('active', 'completed', 'interrupted')),
    expires_at timestamptz NOT NULL,
    stream bytea,
    PRIMARY KEY (owner, request_id)
);
GRANT SELECT, INSERT, UPDATE, DELETE ON chat_turns TO tutor_runtime;
COMMIT;
