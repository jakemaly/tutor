BEGIN;
CREATE TABLE IF NOT EXISTS web_search_counts (
    kind text NOT NULL,
    day date NOT NULL,
    count integer NOT NULL DEFAULT 0,
    PRIMARY KEY (kind, day)
);
GRANT SELECT, INSERT, UPDATE ON web_search_counts TO tutor_runtime;
COMMIT;
