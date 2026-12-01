BEGIN;
CREATE TABLE IF NOT EXISTS tutor_threads (
    id uuid PRIMARY KEY,
    owner text NOT NULL,
    draft text NOT NULL,
    title text,
    status text NOT NULL DEFAULT 'regular' CHECK (status IN ('regular', 'archived')),
    history jsonb NOT NULL DEFAULT '{"messages":[]}'::jsonb,
    last_message_at timestamptz,
    UNIQUE (owner, draft)
);
COMMIT;
