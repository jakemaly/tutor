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
