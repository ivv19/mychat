# MyChat

[English](README.md) · **简体中文**

MyChat 是一款单人使用的聊天应用，对话和长期记忆保存在本机。换一个对话，之前确认过的偏好仍然可以用。展开回复下方的详情，就能看到这次发给模型的记忆、匹配原因，以及仍然可查的来源消息。

[安装与启动](#用-docker-compose-启动) · [功能手册](#功能手册) · [技术栈](#技术栈) · [接口速查](#接口速查) · [验证](#验证)

图里的用户只提到下雨，助手却问起了钢琴曲。点开第一条回复下方的 **带入 1 条记忆**，就能查到这次用了哪条偏好。

![聊天界面中，第一条回复下方显示带入了一条记忆](docs/images/dream.webp)

## 在新对话里验证一条偏好

[启动应用](#用-docker-compose-启动)后，可以用一条虚构的偏好试试。

1. 打开 **记忆库 → 新建**，填入“我喜欢在下雨天听钢琴曲。”，类型选 **偏好**。隐私默认是 **仅本地**。如果使用云端模型，只有在愿意把这段内容发给云端时，才选 **云端可见**。
2. 点 **提交确认**，再到待确认的条目上点 **确认**。即使关闭了自动记忆建议，也可以手动保存。
3. 点 **新对话**，问“下雨天我喜欢听什么？”即使回答正确，也可以展开回复下方的详情，核对这条偏好有没有发给模型。这里能查到模型收到了哪些记忆，无法据此判断每条记忆对回答的影响有多大。
4. 点 **修订**，把“钢琴曲”改成“大提琴曲”。提交后旧版本立即停用，新版本需要再次确认。确认后另开对话再问一次。如果以后都不需要这条记忆，点 **归档** 就能让它退出后续检索。

| 记忆库 | 对话原文 |
| --- | --- |
| <img src="docs/images/mem.webp" alt="偏好条目、带入次数和修订、归档操作" width="275"> | <img src="docs/images/source.webp" alt="点击查看原话后显示的聊天内容和时间" width="275"> |

截图里的偏好来自聊天，点 **查看原话** 可以看到当时说了什么。按上面步骤手动新建的记忆没有关联的原始消息。

有时只想就眼前的事聊几句，可以打开输入框旁的会话选项，勾选 **暂停读写记忆**。聊天记录仍会保存，模型线路也保持不变。删除一条记忆时，原始聊天消息和其他独立保存的记录仍会保留。

## 功能手册

### 选择本轮回应方式

点击输入框旁的「自然回应」打开会话选项。用同一句“周五要交报告，还剩两小时，我有点乱”试试下面三种设置。这些设置会改变给模型的指令，具体措辞取决于接入的模型。

| 回应方式 | 模型会收到什么要求 |
| --- | --- |
| 先听我说 | 简短回应刚才说的具体情况，留出继续讲的空间。等你主动问建议时，再谈怎么做。 |
| 一起理清 | 把已知情况和猜测分开。缺少关键信息时，集中问一个问题，例如报告还缺哪一节。 |
| 帮我想下一步 | 从最小的可执行动作开始，说明前后依赖。给出时间限制时，把步骤安排在这段时间内。 |

想沿用这个选择，点「设为默认」，选择使用范围并在提示中确认。选「仅本轮」会保留之前的默认偏好。显式选择优先于默认偏好。暂停读写记忆时仍可调整当次回应方式，保存默认的按钮会隐藏。[回应规则](src/mychat/chat/response_style.py)

### 查找、整理与导出记忆

| 要完成的操作 | 入口与结果 |
| --- | --- |
| 找出一条旧偏好 | 在「记忆库」输入关键词，点「更多筛选」，按类型、状态和保存期限缩小范围。例如先搜“雨天”，再筛选“偏好”和“已确认”。 |
| 复查改动 | 对比“已取代”和“待确认”两种状态。旧版已停用，新版确认后才有资格进入回复。供云端模型使用的检索还会排除仅本地条目和边界类记忆。 |
| 查最近用了哪些条目 | 选择热、温或冷记忆。热度取决于最近带入时间和累计次数，和保存期限分开计算。点「查看原话」可核对仍可访问的聊天来源。 |
| 保存一份副本 | 点「导出全部记忆」得到 `memories-export.json`。导出范围覆盖整个记忆库，包括仅本地和已归档条目，不受当前筛选条件限制。完整聊天记录另随数据库备份。 |

**期限和热度有什么区别？** [默认归档规则](src/mychat/memory/retention.py)从生效时间开始计算，缺失时使用创建时间。已确认的短期条目超过 7 天、中期条目超过 90 天后进入归档，长期条目不受这两项期限限制。[热度规则](src/mychat/memory/heat.py)将最近 7 天用过的条目标为热记忆，累计带入至少 3 次时窗口延长至 14 天。因此，一条很少用的长期偏好即使显示为冷记忆，也可能在下次匹配时被选中。

### 上传文档和图片

点输入框左侧的「＋」，选取文件后输入要处理的问题。例如，附上两份会议纪要，要求“只列出两次会议中负责人发生变化的任务，附上原文”。默认每次最多 4 个文件，单个文件建议控制在 **8,000,000 字节**以内。网页按 8 MiB 检查，服务端默认按解码后的 8,000,000 字节检查。

| 输入 | 处理方式和限制 |
| --- | --- |
| TXT、Markdown、CSV、DOCX | [文档解析器](src/mychat/documents.py)提取纯文本，默认每份最多取前 24,000 个字符。长文件可按章节拆开。旧版 DOC 需要先另存为 DOCX。 |
| PDF | 读取支持的文本指令。扫描件、特殊字体编码或复杂排版可能导致文字缺失。提取失败时，可以改传原文，或在配置视觉服务后上传页面截图。 |
| 图片 | [视觉服务](src/mychat/vision.py)先生成文字描述，再交给聊天模型。默认关闭，需配置 `MYCHAT_VISION_ENABLED=true` 及可用的识别服务。仅本机模式要求视觉服务运行在回环地址。 |

文件在本机解析后，提取出的内容会加入本轮请求。使用云端聊天时，服务商能收到这些内容。启用云端视觉服务时，图片还会交给视觉服务商处理。

### 提醒、工具与用量

| 设置页 | 操作与结果 |
| --- | --- |
| [主动提醒](src/mychat/proactive/service.py) | 设置时区、静默时段和每日上限，再新建提醒或项目跟进任务。静默时段填从午夜起的分钟数，例如 22 点填 1320。重复间隔按秒填写，留空表示单次。通过投递列表核对是否触发。 |
| [工具与审批](src/mychat/tools/service.py) | 从已注册工具中选择一项，输入 JSON 参数并执行。若请求进入「待审批」，先核对工具名和参数，再决定是否批准。 |
| [用量与审计](src/mychat/chat/service.py) | 按月查看用量，按人民币设置预算。启用后，达到软上限会有提示，预计超过硬上限的受预算约束请求会在调用前被拦下。实际结算以服务商账单为准。 |

## 用 Docker Compose 启动

准备好 Docker 和 Compose v2。在仓库根目录将 [`.env.example`](.env.example) 复制为 `.env`。为 `MYCHAT_DB_PASSWORD` 设置适合放入数据库连接地址的独立密码，并填写一个可用的聊天服务密钥，例如 `MYCHAT_DEEPSEEK_API_KEY` 或 `MYCHAT_KIMI_API_KEY`。不要把 `.env` 提交到 Git。

```sh
docker compose up -d --build
docker compose ps
```

[Compose](compose.yaml) 启动 PostgreSQL 16，执行 Alembic 迁移，随后在 `127.0.0.1:8000` 提供 API。打开[就绪检查](http://127.0.0.1:8000/health/ready)，正常时会看到 `{"status":"ready","database":"available"}`。这里只检查数据库连接。要确认模型能否正常回复，请打开[聊天页](http://127.0.0.1:8000/)发一条短消息。同一服务也提供 [API 文档](http://127.0.0.1:8000/docs)。

启动失败时，用 `docker compose logs api migrate` 查看日志。用 `docker compose down` 停止服务会保留数据库卷。备份和恢复步骤见[运维手册](docs/operations.md)。

## 用 Python 直接运行

先启动 PostgreSQL，创建并激活 Python 3.12 或更新版本的虚拟环境。在同一个终端中设置 `MYCHAT_DATABASE_URL`（以 `postgresql+asyncpg://` 开头）和模型环境变量。[配置模块](src/mychat/config.py)直接读取环境变量，不会自动加载 Compose 使用的 `.env` 文件。

```sh
python -m pip install -e .
python -m alembic upgrade head
python -m uvicorn mychat.app:create_app --factory --host 127.0.0.1 --port 8000
```

使用本地聊天模型时，设置 `MYCHAT_LOCAL_LLAMA_ENABLED=true`，用 `MYCHAT_LOCAL_LLAMA_BASE_URL` 指向已运行的本地 OpenAI 兼容接口，并把 `MYCHAT_LOCAL_LLAMA_UPSTREAM_MODEL` 设为实际安装的模型名。如果只打算在本地聊天，请将云端聊天服务的配置留空。

语义检索单独使用 `MYCHAT_EMBEDDING_MODEL` 和 `MYCHAT_EMBEDDING_BASE_URL`。默认会在 `http://127.0.0.1:11434/v1` 请求 `bge-m3`。嵌入服务不可用时，仍然可以按词匹配。仓库中的 Compose 配置只向 API 容器传入 `api.environment` 中列出的变量。容器内的 `127.0.0.1` 指向容器自身。

## 技术栈

版本范围以 [pyproject.toml](pyproject.toml) 为准，下表列出主要组件的最低版本或部署镜像版本。

| 层 | 组件 | 负责的工作 |
| --- | --- | --- |
| 网页客户端 | HTML、CSS、原生 JavaScript、Service Worker | [聊天界面](src/mychat/web/index.html)与[交互逻辑](src/mychat/web/app.js)管理消息流、引用详情和设置抽屉。[缓存](src/mychat/web/service-worker.js)用于静态资源，发送消息需要后端在线。 |
| API | Python 3.12+、FastAPI 0.115+、Uvicorn 0.34+ | [应用入口](src/mychat/app.py)注册业务路由和生命周期处理，浏览器通过 SSE 接收逐段回复。 |
| 配置与输入校验 | Pydantic 2.10+、pydantic-settings 2.7+ | [配置](src/mychat/config.py)读取环境变量，[请求模型](src/mychat/chat/schemas.py)检查消息、附件和会话选项。 |
| 数据持久化 | PostgreSQL 16、SQLAlchemy 2、asyncpg 0.30+、Alembic 1.14+ | [数据库层](src/mychat/db.py)管理异步连接和会话。迁移在 API 启动前运行。聊天服务在调用模型前后分别操作数据库，避免在等待模型输出时一直占用事务。 |
| 模型接入 | HTTPX 0.28+、DeepSeek、Kimi、本地兼容接口 | [服务注册表](src/mychat/providers/registry.py)管理可用线路。[嵌入客户端](src/mychat/memory/embedding.py)单独请求向量，语义检索可独立于聊天模型配置。 |
| 测试 | pytest 8.3+、pytest-asyncio、aiosqlite、Node.js | [测试集](tests/)覆盖异步服务和网页脚本。SQLite 用于轻量验证，生产配置要求 PostgreSQL。 |

### 一条消息如何得到回复

| 环节 | 实现 |
| --- | --- |
| 选择模型 | [路由模块](src/mychat/providers/router.py)根据可用服务、请求复杂度和云端权限选择模型。[FastAPI 聊天接口](src/mychat/chat/router.py)通过 SSE 向浏览器推送流式事件。 |
| 检索记忆 | [记忆服务](src/mychat/memory/service.py)检查确认状态、有效期和隐私范围。供云端使用的检索会排除仅本地条目和边界类记忆。[词法检索](src/mychat/memory/retrieval.py)会把中文长词拆成相邻的双字组合。[向量检索](src/mychat/memory/vector_search.py)最多取 32 条语义匹配结果，与词法结果合并后最多保留 128 条候选。 |
| 记录本轮上下文 | [聊天服务](src/mychat/chat/service.py)用 SQLAlchemy 保存每轮回复引用的记忆。[网页端](src/mychat/web/app.js)展示匹配原因和引用条目后来的状态变化。[Service Worker](src/mychat/web/service-worker.js)缓存静态资源，发消息仍需连接后端。 |

## 接口速查

服务启动后可在 [本机 API 文档](http://127.0.0.1:8000/docs)查看请求字段和响应结构。以下路径相对于 `http://127.0.0.1:8000`。

| 接口 | 用途 |
| --- | --- |
| [`GET /v1/models`](src/mychat/providers/models_router.py) | 列出模型和配置可用性。实际连通性仍需发送一条消息确认。 |
| [`POST /v1/chat/stream`](src/mychat/chat/router.py) | 网页使用的流式接口，按事件接收回复、附件处理状态和本轮上下文。 |
| [`POST /v1/chat/completions`](src/mychat/chat/openai_router.py) | 为使用 OpenAI 风格消息结构的客户端提供聊天接口。支持字段见本项目的请求模型。 |
| [`POST /v1/memories/browse`](src/mychat/memory/router.py) | 按字面匹配浏览条目，不增加带入次数。可提交 `{"search":"雨天","status":"confirmed","limit":10}`。默认 `cloud_safe=true`，只返回允许云端使用的条目。 |

## 验证

在虚拟环境中安装测试依赖。完整测试还需要 Node.js 执行 JavaScript 用例。在仓库根目录运行下列命令。

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python scripts/eval_memory_lifecycle.py
python scripts/eval_response_context.py --details
```

[记忆生命周期回放](scripts/eval_memory_lifecycle.py)检查记忆的保存、召回和修订，[上下文回放](scripts/eval_response_context.py)检查每轮对话的控制选项。两者使用合成数据和脚本回复，无法衡量真实模型的回答质量。没有 API 密钥时，可用 `python scripts/demo_portfolio.py --sample --port 8025` 做本机启动检查。这条命令会在回环地址启动服务，使用全新的 SQLite 数据库和脚本回复。

[检索基准](scripts/eval_memory_scale.py)可生成合成记录，也可以接入嵌入服务或 ONNX 模型目录。计时不包含回复生成和语音处理。

## 数据与许可

这个单用户服务适合在本机回环地址运行。开启云端聊天、语音、图像识别或位置查询前，请检查各项服务会收到哪些数据。仓库包含源码和合成测试数据。第三方声明见[依赖来源与许可说明](docs/licenses.md)。项目目前未采用开源许可证。
