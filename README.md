# Socratic AI Tutor
Home for U of T TMI's AI-for-education project development

## Run

With Docker:

```sh
cp .env.example .env
docker compose up --build
```

Or run locally (Node.js 22.12+, Python 3.11+, npm, and uv):

```sh
npm install
uv sync --project backend --all-groups
cp .env.example .env
npm run dev
```

Open <http://localhost:5173>. Health check: <http://localhost:8000/api/health>.

## Model

The UI and health check work without a model. For chat, set `LLM_BASE_URL`, `LLM_MODEL`, and an optional `LLM_API_KEY` in `.env`. These settings stay in the backend; restart the services after changes. For Docker logs, run `docker compose logs backend`.

## Attachments

The chat accepts PDF, JPEG, PNG, and WebP files up to 10 MB. PDFs are text-extracted (up to 100 pages and 200,000 characters); images are sent to the configured model, which must support vision. Cite an attachment with `[[cite:SOURCE_ID:PAGE_NUMBER]]`; the backend validates the source and page but does not verify that the page supports the claim. The temporary in-memory attachment store expires files after 24 hours of inactivity and has a 100 MB limit. It is local to one process and is cleared on restart. Attachments are unavailable on Vercel until a shared storage implementation is configured; `AttachmentStore` is the integration boundary for a Postgres and blob storage implementation.

## Whiteboard

Open **Whiteboard** in the top bar to get a single-user [tldraw](https://tldraw.dev) canvas, saved in the browser. Select shapes, type a question, and choose **Ask tutor**: the selection is sent to the chat as a PNG attachment, with any text from the selected shapes, so the model must support vision. The tutor can only read the board, not change it. tldraw needs a license key in production builds; add `VITE_TLDRAW_LICENSE_KEY` to the root `.env` (and to the build environment when deploying). Local development works without one.

## Study elements and previews

Ask for a flashcard, multiple-choice, true/false, or multi-select question to get an interactive native study element. Submitted choices are graded inline; requests for multiple items appear together in a navigable study deck. HTML previews are available only when requested and render in Safe Content Frame, isolated from the app's DOM and origin.

## Checks

To add tutor skills or preview the exact model system prompt, see [Authoring tutor skills](docs/skills.md).

```sh
npm run build
npm run typecheck
npm run lint
npm test
docker compose config -q
docker compose build
```

## Contribute

Use `feature/*` → `dev` → `main`. Pull requests to `dev` need no approval; `main` keeps its approval rule. See [CONTRIBUTING.md](CONTRIBUTING.md).

### Hosted Preview

Use the linked Vercel project's Preview environment for the integration branch. Set these variables on the backend:

- `DATABASE_URL`: pooled connection to the Neon development branch. Apply [the threads migration](backend/migrations/001_tutor_threads.sql) once using that branch's direct connection.
- `AZURE_STORAGE_ACCOUNT_URL`, `AZURE_STORAGE_CONTAINER`, `AZURE_STORAGE_SAS`: private Azure container and a server-only HTTPS SAS with read, create, write, and delete permissions. Rotate the SAS before its expiry. Attachments support PDF, JPEG, PNG, and WebP up to 4 MiB.
- `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`: the Modal snapshot endpoint and its trained `socratic-tutor` alias.
- `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`: optional backend credentials for [startup status](docs/model-startup-status.md).
- `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`, `SENTRY_DSN`: per-turn metadata and sanitized backend errors.

Local runs without Neon or Blob use process memory. Hosted attachment requests require Azure Blob configuration. For a repeatable browser check with a local model stub, run `npm exec -- playwright install --only-shell chromium` once, then `npm run test:smoke`.
