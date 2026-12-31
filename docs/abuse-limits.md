# Chat abuse limits

Each new generation in `POST /api/chat` is admitted through a shared Postgres (Neon) check **before** attachments are read or the model is called (`backend/app/admission.py`).

## Rules

- `CHAT_DAILY_LIMIT` (default 250) admitted replies per guest per UTC day, including Regenerate.
- Web search uses the Parallel Search API (`mode: fast`, `PARALLEL_API_KEY` unset disables it). At most one search per answer. Searches are counted before the request, so failed requests count. Per guest: `WEB_PER_GUEST_DAILY_LIMIT` (default 20) per UTC day; app-wide: `WEB_GLOBAL_DAILY_LIMIT` (default 150) per UTC day. If the counter store is unavailable, or on Vercel without `DATABASE_URL`, the tutor answers without searching.
- One active generation per guest, and at most `CHAT_MAX_CONCURRENT` (default 20) across all instances.
- Requests rejected before admission (oversized, invalid, unconfigured model) use no allowance; input rejected right after admission is discarded and does not count either.
- A completed turn replays without another model call. An interrupted turn can reuse its admission for up to three attempts.
- Stop, errors and the `CHAT_MAX_RUNTIME_S` timeout release the slot; text already streamed stays in the reply. A slot whose worker died is reclaimed when its lease (runtime + 30 s) expires.
- Request size (`CHAT_MAX_REQUEST_BYTES`, `CHAT_MAX_MESSAGES`) and output length (`CHAT_MAX_OUTPUT_TOKENS`) are bounded.
- If admission storage is unreachable, new generations get `503`. On Vercel without `DATABASE_URL`, chat fails closed; locally an in-memory store is used.

## Client contract (#78)

The client supplies the saved thread ID and assistant message ID. An exact retry can replay the saved response. An explicit `request_id` identifies one immutable payload. Requests missing either message or thread identity count separately and cannot be replayed.

Apply migrations 004 and 005 and drain older workers before routing retries to this version. Deleting a thread also deletes its stored replies.

| Case | Status | Body | Headers |
| --- | --- | --- | --- |
| Daily limit | `429` | `{"reason":"daily_limit","limit":250,"reset_at":"2026-12-06T00:00:00Z","detail":"…"}` | `Retry-After: <seconds>` |
| Busy slot | `429` | `{"reason":"concurrent_limit","detail":"A reply is already running."}` | — |
| Retry attempts used up | `409` | `{"reason":"duplicate_request","detail":"…"}` | — |
| Admission storage down | `503` | `{"detail":"…"}` | — |
| Missing, expired or invalid guest credential | `401` | `{"detail":"…"}` | — |

## Guest sessions (#78)

Guests stay anonymous and same-browser. `GET /api/session` sets the `tutor_guest` cookie (HttpOnly, SameSite=Lax) to a signed credential `v1.<token>.<expires>.<HMAC-SHA256>`. The owner key for saved chats, files and admissions is `sha256(token)`.

A valid signature, including an expired signed credential, preserves the owner and can be renewed. Credentials are renewed once half their lifetime has passed (`GUEST_SESSION_TTL_S`, default 30 days); the cookie itself lives a year. Malformed, incorrectly signed and unlisted unsigned cookies receive a new owner and cannot access the old owner's history. Eligible legacy unsigned credentials can be upgraded as described below.

`POST /api/chat` requires a current signed credential and never issues one. Saved-chat and attachment routes remain available during generation limits. Set `GUEST_SESSION_SECRET` to at least 32 random characters and share it across instances. Preserve it across deployments and rollbacks: changing it loses access to existing signed history. A missing or short secret on Vercel makes session and history access fail closed with `503`. Locally, an unset secret is random per process, so restarting loses access to signed history.

### Composer behaviour

The frontend calls `/api/session` before chat, supplies the assistant message ID with each Send/Regenerate, and reads every `/api/chat` response:

- `daily_limit`: the composer shows the configured `limit` and local reset time, and Send, Regenerate, Retry, edits, follow-up prompts and whiteboard questions stay disabled until `reset_at` (remembered across reloads and tabs in this browser).
- `concurrent_limit`: a separate notice says a reply is already running; Send stays available so the guest can retry once it ends.
- `401`: the cached session is dropped so Retry renews the credential first.
- Incognito chats count toward the daily and concurrent limits like other chats, but their message content is not stored in thread history.
- Repeated clicks or Enter presses while a send is pending are ignored; Stop cancels the request and the composer is usable again.

## Database roles

Apply `backend/migrations/*.sql` in order as the database owner. Migration `002` creates the `tutor_runtime` group role, which can read and write `tutor_threads`, `chat_admissions` and `web_search_counts` but cannot create or alter schema objects. Create a login user for the app in Neon and grant it the role:

```sql
CREATE ROLE tutor_app LOGIN PASSWORD '…';
GRANT tutor_runtime TO tutor_app;
```

Use that user in the app's `DATABASE_URL`; keep the owner credentials for migrations only.

## Legacy session rollout

For the production rollout from old main `2279bbb`, migration `008` creates an empty legacy eligibility table. To retain old saved chats, the database owner may explicitly take a one-time snapshot **before any signed-identity version has served this database**. Stop writes during the snapshot and cutover, apply migrations, then run this separate command once against the production database:

```sql
INSERT INTO legacy_guest_owners (owner) SELECT DISTINCT owner FROM tutor_threads;
```

Start the signed deployment only after the snapshot commits. A matching legacy cookie can recover the original owner for two minutes from its first claim. This fixed window lets parallel tabs and lost responses retry without issuing conflicting identities. After it closes, only a signed credential retains access. Requests carrying an expired claimed legacy token receive 401 without changing the cookie; reload to use any recovered signed cookie. If the browser still holds only the old token, it cannot recover that history. The runtime role can mark claims but cannot add eligible owners.

Never repeat the snapshot or populate it from mixed or already-upgraded data. The old token alone would then grant access to signed accounts. A restored backup can also reopen claims. If provenance is uncertain, leave the eligibility table empty.


## Tests

`backend/tests/test_admission.py` covers the rules in memory. The Postgres checks (two instances racing for the last slot, lease expiry, runtime role) run when `TEST_DATABASE_URL` points at a disposable database with superuser rights; CI provides one.
