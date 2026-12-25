# MyChat

**English** · [简体中文](README.zh-CN.md)

MyChat is a single-user chat app that stores conversations and long-term memories on your machine. A memory can carry over to a new conversation. Expand a reply to see which entries went into the model's context, why they matched, and, when available, the messages they came from.

[Installation](#run-with-docker-compose) · [User guide](#user-guide) · [Technology stack](#technology-stack) · [API reference](#api-reference) · [Verification](#verification)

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

## User guide

### Choose a response style

Select **自然回应** next to the input to open the conversation options. Try sending “My report is due Friday and I have two hours left. I feel overwhelmed.” with each of the following styles. The setting changes the instructions sent to the model. The actual reply depends on the provider.

| Style | Instructions sent to the model |
| --- | --- |
| 先听我说 · Listen | Briefly acknowledge a concrete detail and leave room to continue. Wait until the user asks for advice before offering it. |
| 一起理清 · Reflect | Separate known facts from assumptions. Ask a focused question if needed, such as which section of the report is missing. |
| 帮我想下一步 · Plan | Start with the smallest useful action and identify dependencies. Fit the steps into the available time when the user specifies a limit. |

To reuse a style, select **设为默认**, choose the visibility and confirm the proposal. Choosing **仅本轮** keeps your previous default. An explicit selection takes precedence over the saved preference. Pausing memory still allows a style choice for the current turn and hides the option to save a default. See the [style selection rules](src/mychat/chat/response_style.py).

### Find, maintain and export memories

| Task | Steps and result |
| --- | --- |
| Find an old preference | Open **记忆库**, search for a phrase, then open **更多筛选** to narrow by type, status or retention tier. For example, search for `雨天` and choose **偏好** and **已确认**. |
| Check a revision | Compare **已取代** (superseded) and **待确认** (pending). The previous version has retired. The replacement becomes eligible for recall after confirmation. Cloud retrieval also excludes local-only entries and boundaries. |
| Review recent use | Filter by hot, warm or cold. These categories reflect how often and how recently the entry was recalled. Use **查看原话** to inspect a linked source message where available. |
| Keep a copy | **导出全部记忆** downloads `memories-export.json` with the full library, including local-only and archived items, regardless of the current filters. Back up the database separately for complete chat history. |

**Retention and recall frequency.** The [retention rules](src/mychat/memory/retention.py) count from the effective date, falling back to the creation date. By default, confirmed short-term entries are archived after 7 days and medium-term entries after 90 days. Long-term entries have neither cutoff. The [heat calculation](src/mychat/memory/heat.py) labels an entry hot when recalled within the last 7 days, extending that window to 14 days after at least three recalls. A rarely used long-term preference can still qualify for a matching request even when marked cold.

### Attach documents and images

Select **＋** beside the message box, choose your files and enter a question. For example, attach two sets of meeting notes and ask “List only the tasks whose owner changed between these meetings. Quote the relevant lines.” The defaults allow up to four files per turn. Keep each within **8,000,000 bytes**. The browser checks against 8 MiB and the server checks against 8,000,000 decoded bytes.

| Input | Processing and limits |
| --- | --- |
| TXT, Markdown, CSV and DOCX | The [document reader](src/mychat/documents.py) extracts plain text. The default limit is the first 24,000 characters per document. Split longer material by section and convert legacy DOC files to DOCX before uploading. |
| PDF | The reader recognizes a subset of PDF text operations. Scans, custom fonts and complex layouts can leave text missing. Paste the source text or send a screenshot after configuring vision. |
| Image | The [vision provider](src/mychat/vision.py) generates a description for the chat model. Enable it with `MYCHAT_VISION_ENABLED=true` and configure an available endpoint. Local-only requests require a loopback vision service. |

The chat request includes extracted content even when extraction runs locally. A cloud chat provider receives that content. A cloud vision service also receives the image itself.

### Reminders, tools and usage

| Settings panel | Operation and result |
| --- | --- |
| [主动提醒 · Reminders](src/mychat/proactive/service.py) | Set a time zone, quiet hours and daily limit, then add a reminder or project follow-up. Enter quiet times as minutes since midnight, e.g. 1320 for 10 p.m. Enter the repeat interval in seconds or leave it empty for a one-time task. Check the delivery list for triggered tasks. |
| [工具与审批 · Tools and approvals](src/mychat/tools/service.py) | Choose a registered tool, enter JSON arguments and run it. If it appears in **待审批**, check the name and arguments before deciding whether to approve it. |
| [用量与审计 · Usage and audit](src/mychat/chat/service.py) | Review monthly usage and set budget limits in CNY. When enabled, the soft limit triggers a warning. Requests subject to budgeting are blocked before the call if projected spending exceeds the hard limit. Refer to your provider for final charges. |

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

## Technology stack

The table lists minimum versions for the main components or the version of the deployed image. See [pyproject.toml](pyproject.toml) for full dependency ranges.

| Layer | Components | Responsibilities |
| --- | --- | --- |
| Web client | HTML, CSS, plain JavaScript, Service Worker | The [chat interface](src/mychat/web/index.html) and [client logic](src/mychat/web/app.js) handle streamed replies, memory details and settings. The [service worker](src/mychat/web/service-worker.js) caches static resources. Sending a message requires the backend. |
| API | Python 3.12+, FastAPI 0.115+, Uvicorn 0.34+ | The [application entry point](src/mychat/app.py) registers the routes and lifecycle handlers. The browser receives incremental updates via server-sent events (SSE). |
| Configuration and validation | Pydantic 2.10+, pydantic-settings 2.7+ | [Settings](src/mychat/config.py) reads environment variables. [Request schemas](src/mychat/chat/schemas.py) validate messages, attachments and conversation options. |
| Persistence | PostgreSQL 16, SQLAlchemy 2, asyncpg 0.30+, Alembic 1.14+ | The [database layer](src/mychat/db.py) manages async connections and sessions. Compose applies migrations before API startup. The chat service separates database work before and after streaming to avoid holding a transaction open during generation. |
| Model access | HTTPX 0.28+, DeepSeek, Kimi, compatible local endpoints | The [provider registry](src/mychat/providers/registry.py) tracks available routes. The [embedding client](src/mychat/memory/embedding.py) has its own endpoint so semantic retrieval can be configured independently. |
| Tests | pytest 8.3+, pytest-asyncio, aiosqlite, Node.js | The [test suite](tests/) covers async services and client scripts. SQLite supports lightweight checks. Production settings require PostgreSQL. |

### How a turn works

| Stage | Implementation |
| --- | --- |
| Select a provider | [Routing](src/mychat/providers/router.py) considers configured providers, request complexity and cloud permission. [FastAPI](src/mychat/chat/router.py) streams events to the browser over SSE. |
| Find relevant entries | The [memory service](src/mychat/memory/service.py) checks confirmation, validity and privacy. Cloud retrieval excludes local-only entries and boundaries. [Lexical ranking](src/mychat/memory/retrieval.py) uses words and overlapping Chinese character pairs. [Vector search](src/mychat/memory/vector_search.py) can bring in up to 32 semantic matches within a combined pool of 128 candidates. |
| Keep a record | [Chat persistence](src/mychat/chat/service.py) stores per-turn context references through SQLAlchemy. [The web client](src/mychat/web/app.js) displays match reasons and later changes to the cited entry. The [service worker](src/mychat/web/service-worker.js) caches static assets. Sending messages requires the backend. |

## API reference

Open the [local API docs](http://127.0.0.1:8000/docs) for request fields and response schemas. The paths below are relative to `http://127.0.0.1:8000`.

| Endpoint | Purpose |
| --- | --- |
| [`GET /v1/models`](src/mychat/providers/models_router.py) | Inspect the model catalog and configuration status. Send a real message to check connectivity. |
| [`POST /v1/chat/stream`](src/mychat/chat/router.py) | Receive the web client's stream of reply text, attachment status and context details. |
| [`POST /v1/chat/completions`](src/mychat/chat/openai_router.py) | Chat with clients that use the OpenAI message format. Refer to the request schema for supported fields. |
| [`POST /v1/memories/browse`](src/mychat/memory/router.py) | Browse literal matches without increasing recall counts. Try `{"search":"雨天","status":"confirmed","limit":10}`. The default `cloud_safe=true` restricts results to entries suitable for cloud use. |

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
