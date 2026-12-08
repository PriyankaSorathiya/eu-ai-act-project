# Step 10: Docker, tests and CI/CD

## What we did
- **Docker images** for the API and the chat page, and one `docker-compose.yml` that starts
  **Qdrant + API + chat page** with one command.
- **77 automatic tests** with pytest.
- **GitHub Actions**: on every push, GitHub runs all tests and a small search evaluation.
  On the `main` branch it also builds the Docker images and saves them on GitHub (ghcr.io) for Step 11.

## Why
- **Docker:** "it works on my laptop" is not enough. A Docker image contains the code, Python, all packages and
  settings, so it runs the same on any computer and in the cloud.
- **docker-compose:** the app has 3 parts. One file describes how they connect; one command starts them.
- **Tests:** every change could break something. Tests find it in seconds instead of in front of a user.
- **CI/CD** (continuous integration / continuous delivery): the checks run automatically, always, for every
  change. A green check mark on GitHub shows recruiters that the project is maintained properly.

## How
- `Dockerfile` (API): Python 3.12 slim, **CPU-only PyTorch** (much smaller), the spaCy models, the code and the
  parsed laws. The chunks are made during the build. For the cloud, the AI models are put into the image
  (`PRELOAD_MODELS=true`); locally they are kept in a Docker volume so they are downloaded only once.
- `ui/Dockerfile`: only Streamlit + requests (small).
- `docker-compose.yml` uses **profiles**: `docker compose up -d` still starts only Qdrant (Step 3);
  `docker compose --profile app up -d --build` starts everything.
- Inside Docker, `localhost` means the container itself. So the API uses `http://qdrant:6333` (the service name)
  and `http://host.docker.internal:11434` to reach Ollama on your laptop.
- **The CI evaluation** can't download big models on every push. It checks keyword search + article lookup on
  the 47 answerable test questions and fails if hit@6 falls below 80 % (today: 87 %). If a change breaks
  parsing, chunking or search, the check turns red.
- The parsed laws (`data/processed/laws.jsonl`, 2.4 MB) are now saved in git, so CI and the Docker build have
  them. (EU law texts may be reused with the source named: © European Union, https://eur-lex.europa.eu.)

## Files
| File | What it does |
|---|---|
| `Dockerfile`, `ui/Dockerfile`, `.dockerignore` | the images |
| `docker-compose.yml` | Qdrant + API + UI |
| `.github/workflows/ci.yml` | GitHub Actions |
| `src/ci_eval.py` | the small evaluation for CI |
| `requirements-api.txt`, `requirements-ui.txt`, `requirements-ci.txt` | packages for each part |
