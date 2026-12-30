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
npm ci
uv sync --project backend --all-groups --frozen
cp .env.example .env
npm run dev
```

Open <http://localhost:5173>. [Health](http://localhost:8000/api/health) reports liveness. [Readiness](http://localhost:8000/api/ready) checks configuration without calling the database or waking a GPU.

## Before public rollout

1. Back up the database and drain older workers. Apply the [migrations](backend/migrations) in filename order as the owner. Follow the [legacy session procedure](docs/abuse-limits.md#legacy-session-rollout) before serving signed sessions on an eligible legacy database.
2. Use the restricted runtime role, a shared guest secret and an explicit [spend reservation](docs/abuse-limits.md#spend-reservations-and-guest-sessions). Enforce a separate provider budget. Verify storage [access and expiry](docs/study-documents.md) across two instances.
3. Set the trained model alias to `socratic-tutor`. Run the [trained endpoint checks](docs/modal-serving.md#release-checks-and-capacity) after startup and snapshot restore. Rehearse a rollback with the same guest secret and a verified trained adapter.
4. Check guest chat, cancellation, replay after reload, file downloads and My learning on staging. My learning records optional linear-equation practice and distinguishes assisted work from first unaided attempts. It does not predict mastery.

## Checks

To add tutor skills or preview the exact model system prompt, see [Authoring tutor skills](docs/skills.md).
Set `TEST_DATABASE_URL` to a disposable PostgreSQL 16 database for the integration tests. These tests reset tables and create roles. GitHub Actions provisions an isolated instance.

```sh
npm run build
npm run typecheck
npm run lint
npm test
npm run test --workspace frontend
npm exec -- playwright install --only-shell chromium
npm run test:smoke
docker compose config -q
docker compose build
```

## Contribute

Use `feature/*` → `dev` → `main`. Pull requests to `dev` need no approval; `main` keeps its approval rule. See [CONTRIBUTING.md](CONTRIBUTING.md).
<img width="250" height="250" alt="TMI" src="https://github.com/user-attachments/assets/b8ad07ea-32e6-4211-ae42-486a1cadb07f" />
