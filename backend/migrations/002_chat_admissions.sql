-- Run with the database owner role, never with the runtime role in DATABASE_URL.
BEGIN;
CREATE TABLE IF NOT EXISTS chat_admissions (
    owner text NOT NULL,
    request_id text NOT NULL,
    day date NOT NULL,
    status text NOT NULL CHECK (status IN ('active', 'finished')),
    attempts integer NOT NULL DEFAULT 1,
    lease_expires_at timestamptz NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (owner, request_id)
);
CREATE INDEX IF NOT EXISTS chat_admissions_owner_day ON chat_admissions (owner, day);
CREATE INDEX IF NOT EXISTS chat_admissions_active
    ON chat_admissions (lease_expires_at) WHERE status = 'active';

-- The app connects as a login user that is a member of this role; it can read and write rows
-- but cannot create, alter, or drop schema objects, so it cannot run migrations.
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'tutor_runtime') THEN
        CREATE ROLE tutor_runtime NOLOGIN;
    END IF;
END
$$;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO tutor_runtime;
GRANT SELECT, INSERT, UPDATE, DELETE ON tutor_threads, chat_admissions TO tutor_runtime;
COMMIT;
