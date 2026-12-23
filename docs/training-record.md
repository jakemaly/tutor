# Training and evaluation record

The server writes one row to `chat_attempts` for every Tutor generation in a saved chat (`backend/app/attempts.py`, migration `003`). `tutor_threads.history` is still the browser-written copy the UI loads; nothing in the UI reads `chat_attempts`.

## Fields shared with #81 and #82

| Field | Meaning |
| --- | --- |
| `owner`, `attempt_id` | Primary key. `attempt_id` is the request's `request_id`. A network retry sends the same ID and updates the same row; Send and Regenerate use a new one. |
| `thread_id`, `parent_message_id`, `assistant_message_id` | Where the reply sits in the saved chat. Use `assistant_message_id` to find the attempt behind a saved reply after a reload. |
| `regenerated_from_attempt_id` | The attempt this one replaced. The browser names the replaced message; the server links it only within the same guest, chat and question. |
| `prompt_context_id` | Equal only when the chat, prompt revision, ordered inputs and source files match. |
| `input_messages`, `reply`, `reply_tools` | The ordered prefix with message IDs, then the text and tool cards the student was shown. One row is enough to rebuild its branch. |
| `source_refs` | ID, media type and SHA-256 of each file sent in the chat. Bytes stay in Blob. |
| `model`, `model_revision`, `prompt_revision` | `LLM_MODEL`, optional `LLM_MODEL_REVISION`, and a hash of the system and compaction prompts and settings. |
| `status` | `completed`, `cancelled`, `timeout`, `error`, or `running`. Only `completed` is a whole reply; a row left `running` lost its worker. |
| `notice_version` | `DATA_USE_NOTICE_VERSION` when the reply was generated, or null. |
| `trace_id` | Langfuse trace, when tracing is on. |
| `schema_version`, `tries` | Record format, and how many times this attempt was sent. |

Behaviour to know about:

- The inputs are the original messages. When a long chat is compacted, the summary sent to the model is not recorded.
- A reply cut off by `CHAT_MAX_OUTPUT_TOKENS` is recorded as `completed`.
- `input_messages` can contain names, filenames and other personal details. Exports must de-identify them.
- Deleting a chat deletes its attempts.
- If the record can't be written, the error is logged and the student still gets the reply.

## Data-use notice

Leave `DATA_USE_NOTICE_VERSION` unset until the app shows guests a notice, and change it whenever the wording changes. `conversation_eligible` accepts a chat only if every attempt has a version and the record reaches back to the first message.

## Setup and tests

Apply `backend/migrations/003_chat_attempts.sql` as the database owner before deploying. `backend/tests/fixtures/training_record.json` is the synthetic conversation shared by #80, #81 and #82, replayed by `backend/tests/test_attempts.py` in memory and, with `TEST_DATABASE_URL`, on Postgres.
