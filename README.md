# MyChat

**English** · [简体中文](README.zh-CN.md)

MyChat is a single-user chat app that stores conversations and long-term memories on your machine. A memory can carry over to a new conversation. Expand a reply to see which entries went into the model's context, why they matched, and, when available, the messages they came from.

In this sample exchange, the user mentions rain. The assistant brings up piano music. The **带入 1 条记忆** label below the reply links that turn to one saved preference.

![MyChat conversation with a memory count beneath the first reply](docs/images/dream.webp)

## Follow a preference across chats

The web interface is in Chinese. After [starting the app](#run-with-docker-compose), try the following with a fictional preference.

1. Open **记忆库 → 新建** (Memory library → New). Enter `我喜欢在下雨天听钢琴曲。` (“I like listening to piano music on rainy days”). Choose **偏好** (Preference). The default **仅本地** keeps the entry local. For a cloud model, choose **云端可见** only for data you agree to send.
2. Select **提交确认**, then **确认** on the pending entry. Manual entry works with automatic memory proposals disabled.
3. Start **新对话** (New chat) and ask `下雨天我喜欢听什么？` (“What do I like to listen to on rainy days?”). Open the details below the reply. Check the matched entry even if the model answers correctly. The panel records what the model received, but cannot tell you how much a memory influenced the answer.
4. Select **修订** (Revise) and change “piano” to “cello”. Submitting a revision retires the old version immediately. Confirm the replacement, then ask again in another new chat. **归档** (Archive) removes an entry from future recall.

| Memory library | Original message |
| --- | --- |
| <img src="docs/images/mem.webp" alt="A confirmed preference with recall count, revision and archive controls" width="275"> | <img src="docs/images/source.webp" alt="The original message about piano music with its timestamp" width="275"> |

**查看原话** opens a linked chat message when one exists. The screenshots use a chat-derived preference. A manually added entry has no original chat message.

For a conversation where saved preferences would get in the way, open the options beside the input and enable **暂停读写记忆**. Chat history is still saved and model routing stays the same. Deleting a memory also leaves its original message and independently stored records in place.

## Run with Docker Compose

Use Docker with Compose v2. From the repository root, copy [`.env.example`](.env.example) to `.env`. Set a private `MYCHAT_DB_PASSWORD` suitable for use in a database URL and supply a chat provider key such as `MYCHAT_DEEPSEEK_API_KEY` or `MYCHAT_KIMI_API_KEY`. Keep this file out of Git.

```sh
docker compose up -d --build
docker compose ps
```

[Compose](compose.yaml) starts PostgreSQL 16, runs Alembic migrations, then exposes the API on `127.0.0.1:8000`. [Readiness](http://127.0.0.1:8000/health/ready) should report `{"status":"ready","database":"available"}`. This checks the database only. Send a short message in the [app](http://127.0.0.1:8000/) to verify the model connection. The [API reference](http://127.0.0.1:8000/docs) is served by the same process.

Check `docker compose logs api migrate` if startup fails. Stop with `docker compose down` to retain the database volume. The [operations guide](docs/operations.md) covers backup and restore in Chinese.

## Run directly with Python

Use Python 3.12+ in an activated virtual environment and a running PostgreSQL database. Set `MYCHAT_DATABASE_URL` (using the `postgresql+asyncpg://` scheme) and your model settings in the same shell. [Settings](src/mychat/config.py) reads environment variables directly. The Compose `.env` file is not loaded automatically.

```sh
python -m pip install -e .
python -m alembic upgrade head
python -m uvicorn mychat.app:create_app --factory --host 127.0.0.1 --port 8000
```

For a local chat model, set `MYCHAT_LOCAL_LLAMA_ENABLED=true`, point `MYCHAT_LOCAL_LLAMA_BASE_URL` at a running OpenAI-compatible local API, and set `MYCHAT_LOCAL_LLAMA_UPSTREAM_MODEL` to the installed model name. For local-only chat, leave cloud providers unconfigured.

Semantic recall uses separate settings, `MYCHAT_EMBEDDING_MODEL` and `MYCHAT_EMBEDDING_BASE_URL`. The defaults expect `bge-m3` at `http://127.0.0.1:11434/v1`. A missing embedding service leaves lexical matching available. The supplied Compose file forwards only the settings listed under `api.environment`. Inside that container, `127.0.0.1` refers to the container itself.

## How a turn works

| Stage | Implementation |
| --- | --- |
| Select a provider | [Routing](src/mychat/providers/router.py) considers configured providers, request complexity and cloud permission. [FastAPI](src/mychat/chat/router.py) streams events to the browser over SSE. |
| Find relevant entries | The [memory service](src/mychat/memory/service.py) checks confirmation, validity and privacy. Cloud retrieval excludes local-only entries and boundaries. [Lexical ranking](src/mychat/memory/retrieval.py) uses words and overlapping Chinese character pairs. [Vector search](src/mychat/memory/vector_search.py) can bring in up to 32 semantic matches within a combined pool of 128 candidates. |
| Keep a record | [Chat persistence](src/mychat/chat/service.py) stores per-turn context references through SQLAlchemy. [The web client](src/mychat/web/app.js) displays match reasons and later changes to the cited entry. The [service worker](src/mychat/web/service-worker.js) caches static assets. Sending messages requires the backend. |

## Verification

Install the test dependencies in the Python environment. The full suite also needs Node.js for JavaScript tests. Run from the repository root.

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python scripts/eval_memory_lifecycle.py
python scripts/eval_response_context.py --details
```

The [lifecycle replay](scripts/eval_memory_lifecycle.py) exercises persistence, recall and revision. The [context replay](scripts/eval_response_context.py) checks per-turn controls. Both use synthetic data and scripted providers, so they cannot measure live answer quality. For a key-free local smoke check, `python scripts/demo_portfolio.py --sample --port 8025` starts a loopback server with a fresh SQLite database and scripted replies.

The [retrieval benchmark](scripts/eval_memory_scale.py) generates synthetic records and optionally uses an embedding endpoint or an ONNX model directory. Its timings exclude reply generation and voice processing.

## Data and licensing

Keep this single-user deployment on loopback. Review where data goes before enabling cloud chat, speech, vision or location services. The repository includes source and synthetic test fixtures. See [third-party notices](docs/licenses.md). The project has not adopted an open-source license.
