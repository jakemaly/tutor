BEGIN;
CREATE TABLE IF NOT EXISTS legacy_guest_owners (
    owner text PRIMARY KEY,
    claimed_at timestamptz
);
GRANT SELECT, UPDATE (claimed_at) ON legacy_guest_owners TO tutor_runtime;
COMMIT;
