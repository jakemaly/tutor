# Chat abuse limits

Every `POST /api/chat` is admitted through a shared Postgres (Neon) check **before** attachments are read or the model is called (`backend/app/admission.py`).

## Rules

- `CHAT_DAILY_LIMIT` (default 250) admitted replies per guest per UTC day, including Regenerate.
- One active generation per guest, and at most `CHAT_MAX_CONCURRENT` (default 20) across all instances.
- Requests rejected before admission (oversized, invalid, unconfigured model) use no allowance; input rejected right after admission is discarded and does not count either.
- A retry with the same `request_id` reuses the original admission (up to 3 attempts in total).
- Stop, errors and the `CHAT_MAX_RUNTIME_S` timeout release the slot; text already streamed stays in the reply. A slot whose worker died is reclaimed when its lease (runtime + 30 s) expires.
- Request size (`CHAT_MAX_REQUEST_BYTES`, `CHAT_MAX_MESSAGES`) and output length (`CHAT_MAX_OUTPUT_TOKENS`) are bounded.
- If admission storage is unreachable, new generations get `503`. On Vercel without `DATABASE_URL`, chat fails closed; locally an in-memory store is used.

## Client contract (#78)

Send a fresh `request_id` (`[A-Za-z0-9_-]{1,128}`, e.g. a UUID) with each Send/Regenerate and reuse it only when retrying that same request.

| Case | Status | Body | Headers |
| --- | --- | --- | --- |
| Daily limit | `429` | `{"reason":"daily_limit","limit":250,"reset_at":"2026-12-06T00:00:00Z","detail":"…"}` | `Retry-After: <seconds>` |
| Busy slot | `429` | `{"reason":"concurrent_limit","detail":"A reply is already running."}` | — |
| Retry attempts used up | `409` | `{"reason":"duplicate_request","detail":"…"}` | — |
| Admission storage down | `503` | `{"detail":"…"}` | — |
| Missing, expired or invalid guest credential | `401` | `{"detail":"…"}` | — |

## Guest sessions (#78)

Guests stay anonymous and same-browser; the limits above are the only gate. `GET /api/session` sets the `tutor_guest` cookie (HttpOnly, SameSite=Lax) to a signed credential `v1.<token>.<expires>.<HMAC-SHA256>`:

- The owner key for saved chats, files and admissions is still `sha256(token)`, so existing guests keep everything. A legacy bare-token cookie, an expired credential, or one signed with an older secret is re-signed for the **same** token; only a missing or malformed cookie starts a new guest.
- Each `/api/session` call renews the credential for `GUEST_SESSION_TTL_S` (default 30 days), and saved-chat routes renew it once half its lifetime has passed; the cookie itself lives a year so an expired credential can still be renewed.
- `POST /api/chat` requires a current credential signed with `GUEST_SESSION_SECRET` and never issues one. Anything else gets `401` before admission, so it uses no allowance and never reaches the model.
- Saved-chat and attachment routes accept any credential for the guest's token, so saved work stays reachable during a limit or after expiry.

Set `GUEST_SESSION_SECRET` (32+ random characters, e.g. `openssl rand -base64 48`) and share it across instances. Without it, Vercel deployments fail chat closed with `503`; locally a random per-process secret is used and the browser re-signs automatically after a restart.

### Composer behaviour

The frontend calls `/api/session` before chat, sends a fresh `request_id` with each Send/Regenerate, and reads every `/api/chat` response:

- `daily_limit`: the composer shows the configured `limit` and local reset time, and Send, Regenerate, Retry, edits, follow-up prompts and whiteboard questions stay disabled until `reset_at` (remembered across reloads and tabs in this browser).
- `concurrent_limit`: a separate notice says a reply is already running; Send stays available so the guest can retry once it ends.
- `401`: the cached session is dropped so Retry renews the credential first.
- Repeated clicks or Enter presses while a send is pending are ignored; Stop cancels the request and the composer is usable again.

## Database roles

Apply `backend/migrations/*.sql` in order as the database owner. Migration `002` creates the `tutor_runtime` group role, which can read and write `tutor_threads` and `chat_admissions` (and `chat_attempts` from `003`) but cannot create or alter schema objects. Create a login user for the app in Neon and grant it the role:

```sql
CREATE ROLE tutor_app LOGIN PASSWORD '…';
GRANT tutor_runtime TO tutor_app;
```

Use that user in the app's `DATABASE_URL`; keep the owner credentials for migrations only.

## Tests

`backend/tests/test_admission.py` covers the rules in memory. The Postgres checks (two instances racing for the last slot, lease expiry, runtime role) run when `TEST_DATABASE_URL` points at a disposable database with superuser rights; CI provides one.
