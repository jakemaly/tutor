-- Run with the database owner role, never with the runtime role in DATABASE_URL.
BEGIN;
-- One server-written record per assistant generation, for training and evaluation (#80).
-- tutor_threads.history stays the browser-written copy used by the UI.
CREATE TABLE IF NOT EXISTS chat_attempts (
    owner text NOT NULL,
    attempt_id text NOT NULL,
    schema_version integer NOT NULL DEFAULT 1,
    -- Deleting a chat also deletes its training record.
    thread_id uuid NOT NULL REFERENCES tutor_threads (id) ON DELETE CASCADE,
    parent_message_id text,
    assistant_message_id text,
    regenerated_from_attempt_id text,
    prompt_context_id text NOT NULL,
    input_messages jsonb NOT NULL,
    source_refs jsonb NOT NULL DEFAULT '[]'::jsonb,
    reply text NOT NULL DEFAULT '',
    reply_tools jsonb NOT NULL DEFAULT '[]'::jsonb,
    model text,
    model_revision text,
    prompt_revision text NOT NULL,
    notice_version text,
    -- Only 'completed' is a whole reply. A row left 'running' lost its worker.
    status text NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'completed', 'cancelled', 'timeout', 'error')),
    tries integer NOT NULL DEFAULT 1,
    trace_id text,
    created_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    PRIMARY KEY (owner, attempt_id)
);
CREATE INDEX IF NOT EXISTS chat_attempts_thread ON chat_attempts (thread_id, created_at);
GRANT SELECT, INSERT, UPDATE, DELETE ON chat_attempts TO tutor_runtime;
COMMIT;
