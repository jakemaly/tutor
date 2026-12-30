BEGIN;
CREATE TABLE IF NOT EXISTS learning_state (
    owner text PRIMARY KEY,
    state jsonb NOT NULL DEFAULT '{"attempts":{}}'::jsonb,
    context text
);
ALTER TABLE learning_state ADD COLUMN IF NOT EXISTS context text;
GRANT SELECT, INSERT, UPDATE, DELETE ON learning_state TO tutor_runtime;
COMMIT;
