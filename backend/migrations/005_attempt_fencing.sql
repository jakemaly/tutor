BEGIN;
ALTER TABLE chat_turns ADD COLUMN IF NOT EXISTS attempt_id text;
ALTER TABLE chat_turns ADD COLUMN IF NOT EXISTS base_head text;
ALTER TABLE chat_admissions ADD COLUMN IF NOT EXISTS attempt_id text;
COMMIT;
