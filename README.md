# MyChat

[English](README.md) · [简体中文](README.zh-CN.md)

MyChat is a single-user, local-first chat application with inspectable cross-conversation memory. A reply's context panel shows which memories were supplied to the model, how they matched, and the source message when it is still available.

## Install and run

The Compose setup provisions PostgreSQL 16, runs Alembic migrations, and binds the API to `127.0.0.1:8000`.

1. Copy [`.env.example`](.env.example) to `.env` and set your own `MYCHAT_DB_PASSWORD`. Enable a supported provider, for example by supplying `MYCHAT_DEEPSEEK_API_KEY` or `MYCHAT_KIMI_API_KEY`. Keep `.env` local.
2. Run `docker compose up -d --build`.
3. Check `GET /health/ready` and open [the app](http://127.0.0.1:8000/) or [API docs](http://127.0.0.1:8000/docs).

For a manual start, create a virtual environment with Python 3.12 or newer and run `python -m pip install -e .`. Export `MYCHAT_DATABASE_URL` for your own PostgreSQL database and set your model configuration in the same shell. Run `python -m alembic upgrade head`, then `python -m uvicorn mychat.app:create_app --factory --host 127.0.0.1 --port 8000`. The Python settings loader reads environment variables. It does not automatically load the Compose `.env` file.

For a local model with the manual setup, enable `MYCHAT_LOCAL_LLAMA_ENABLED`, point `MYCHAT_LOCAL_LLAMA_BASE_URL` to the local API, and set `MYCHAT_LOCAL_LLAMA_UPSTREAM_MODEL` to the actual installed model. Optional semantic search uses `MYCHAT_EMBEDDING_MODEL` and `MYCHAT_EMBEDDING_BASE_URL` independently of chat routing. See the [configuration example](.env.example) and [operations guide](docs/operations.md) (Chinese).

## Architecture and verification

| Layer | Implementation |
| --- | --- |
| API and inference | FastAPI and Uvicorn, SSE for streaming, and adapters for local and cloud models |
| Memory | SQLAlchemy models, Alembic migrations, lexical retrieval and optional semantic candidates, and per-turn context references |
| Browser | HTML, CSS, and JavaScript. The service worker caches the static shell. Chat requires the backend. |

Install `python -m pip install -e ".[test]"` in the virtual environment. Install Node.js before running the full suite to include the JavaScript-backed tests. Run these commands from the repository root.

```sh
python -m pytest -q
python scripts/eval_memory_lifecycle.py
python scripts/eval_response_context.py --details
```

An optional local smoke check runs with scripted replies and a fresh SQLite database using `python scripts/demo_portfolio.py --sample --port 8025`. It binds to loopback and requires no API key.

The replays exercise persistence, recall, revisions, and per-turn controls with synthetic data and scripted providers. They do not score live model replies. The [retrieval benchmark](scripts/eval_memory_scale.py) can generate synthetic records and accept an optional embedding service or ONNX model directory. It excludes response generation and voice processing from its latency measurements.

## Data boundaries and licensing

The included setup is for a single user on loopback. Review configuration before using sensitive data with cloud providers or optional speech, vision, or location services. Deleting a standalone memory leaves its original chat message and other independently stored records in place.

This release contains source, a scripted demo, and synthetic tests. Respect the [third-party notices](docs/licenses.md). The project has not adopted an open-source license.
