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

## Checks

To add tutor skills or preview the exact model system prompt, see [Authoring tutor skills](docs/skills.md).
Chat usage limits and database roles are described in [Chat abuse limits](docs/abuse-limits.md).
What the server records for training and evaluation is described in [Training and evaluation record](docs/training-record.md).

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
<img width="250" height="250" alt="TMI" src="https://github.com/user-attachments/assets/b8ad07ea-32e6-4211-ae42-486a1cadb07f" />
