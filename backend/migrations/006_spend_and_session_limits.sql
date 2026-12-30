BEGIN;
CREATE TABLE IF NOT EXISTS chat_spend_days (
    day date PRIMARY KEY,
    units bigint NOT NULL CHECK (units >= 0)
);
CREATE TABLE IF NOT EXISTS guest_session_mints (
    day date PRIMARY KEY,
    count bigint NOT NULL CHECK (count >= 0)
);
GRANT SELECT, INSERT, UPDATE ON chat_spend_days, guest_session_mints TO tutor_runtime;
COMMIT;
