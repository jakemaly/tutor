# Chat abuse limits

Every new generation in `POST /api/chat` is admitted through a shared Postgres (Neon) check **before** attachments are read or the model is called (`backend/app/admission.py`).

## Rules

- `CHAT_DAILY_LIMIT` (default 250) admitted replies per guest per UTC day, including Regenerate.
- One active generation per guest, and at most `CHAT_MAX_CONCURRENT` (default 20) across all instances.
- Requests rejected before admission use no allowance. Input rejected after admission is discarded from the per-guest count but retains its spend reservation.
- A completed turn replays without model calls or new reservations. Retrying an interrupted turn reserves spend again and reuses the guest admission for up to three attempts.
- Stop, errors and the `CHAT_MAX_RUNTIME_S` timeout release the slot; text already streamed stays in the reply. A slot whose worker died is reclaimed when its lease (runtime + 30 s) expires.
- Request size (`CHAT_MAX_REQUEST_BYTES`, `CHAT_MAX_MESSAGES`) and output length (`CHAT_MAX_OUTPUT_TOKENS`) are bounded.
- If admission storage is unreachable, new generations get `503`. On Vercel without `DATABASE_URL`, chat fails closed; locally an in-memory store is used.

## Client contract (#78)

Send the saved thread ID and assistant message ID for durable history. The server identifies exact retries by the request payload, including the assistant message ID. A client can supply an explicit `request_id` for one immutable payload. Requests without both thread and assistant IDs count separately and cannot be replayed.

Apply migrations 004 through 006 before enabling this version. Drain earlier workers before routing retries to the new version. Older workers do not check the attempt identifier when releasing a slot. Deleting a thread also deletes its stored replies.

| Case | Status | Body | Headers |
| --- | --- | --- | --- |
| Daily limit | `429` | `{"reason":"daily_limit","limit":250,"reset_at":"2026-12-06T00:00:00Z","detail":"…"}` | `Retry-After: <seconds>` |
| Busy slot | `429` | `{"reason":"concurrent_limit","detail":"A reply is already running."}` | — |
| Retry attempts used up | `409` | `{"reason":"duplicate_request","detail":"…"}` | — |
| Daily spend budget | `429` | `{"reason":"spend_daily_limit","reset_at":"…","detail":"…"}` | `Retry-After: <seconds>` |
| Lifetime spend budget | `503` | `{"reason":"spend_total_limit","detail":"…"}` | — |
| Admission storage down | `503` | `{"detail":"…"}` | — |
| Missing, expired or invalid guest credential | `401` | `{"detail":"…"}` | — |

## Spend reservations and guest sessions

Each generation attempt reserves `CHAT_SPEND_RESERVATION_UNITS` micro Canadian dollars (1,000,000 units = C$1) before model execution. Local development defaults to 10,000 units (500 attempts per UTC day); this is not an estimate of model cost. On Vercel, explicitly set this value to a verified worst-case cost or session issuance and chat fail closed with 503. Leaving it unset is the safe way to disable admission until a bound is established. Shared Postgres counters deny admission above C$5 per UTC day or C$150 across the lifetime of the database. The total does not reset monthly. Retries, stopped generations, failed generations and discarded admissions keep their reservations. Local in-memory counters reset on process restart and are only suitable for local development. Apply migration 006 before deploying.

This is an admission budget, not a provider billing meter. Before enabling a model, the operator must set the reservation to at least the worst-case cost of **all** model calls in one generation, including retries, tool loops, cold starts, billed idle time, input and output tokens, provider charges, and currency conversion. The request and model limits must actually bound those calls and costs. If no bound at or below C$5 can be established, do not enable generation. Monitor provider billing independently; other workloads, price changes and charges outside this app are not covered. Preserve and back up `chat_spend_days`; deleting or restoring old counters weakens the lifetime cap.

`GUEST_SESSION_DAILY_MINT_LIMIT` bounds credential issuance and renewal globally per UTC day (default 1000). Existing current credentials remain usable without minting. A shared storage failure returns 503; exhausting the mint limit returns 429. This global bound can deny new sessions during abuse. Shared Postgres is required across workers.

`GET /api/session` issues the existing signed `v1.<token>.<expires>.<HMAC-SHA256>` format. A valid signature, including an expired signed credential, preserves the owner and can be renewed. Unsigned, malformed, and incorrectly signed cookies receive a new owner and cannot access the old owner's history. Legacy unsigned sessions cannot be migrated securely. Preserve `GUEST_SESSION_SECRET` across deploys and rollbacks; losing or changing it loses access to existing history. A missing secret on Vercel fails session and history access closed with 503. Set a shared secret of at least 32 random characters.

### Composer behaviour

The frontend calls `/api/session` before chat, supplies the assistant message ID with each Send/Regenerate, and reads every `/api/chat` response:

- `daily_limit`: the composer shows the configured `limit` and local reset time, and Send, Regenerate, Retry, edits, follow-up prompts and whiteboard questions stay disabled until `reset_at` (remembered across reloads and tabs in this browser).
- `concurrent_limit`: a separate notice says a reply is already running; Send stays available so the guest can retry once it ends.
- `401`: the cached session is dropped so Retry renews the credential first.
- Repeated clicks or Enter presses while a send is pending are ignored; Stop cancels the request and the composer is usable again.

## Database roles

Apply `backend/migrations/*.sql` in order as the database owner. Migration `002` creates the `tutor_runtime` group role, which can read and write `tutor_threads` and `chat_admissions` but cannot create or alter schema objects. Create a login user for the app in Neon and grant it the role:

```sql
CREATE ROLE tutor_app LOGIN PASSWORD '…';
GRANT tutor_runtime TO tutor_app;
```

Use that user in the app's `DATABASE_URL`; keep the owner credentials for migrations only.

## Tests

`backend/tests/test_admission.py` covers the rules in memory. The Postgres checks (two instances racing for the last slot, lease expiry, runtime role) run when `TEST_DATABASE_URL` points at a disposable database with superuser rights; CI provides one.
