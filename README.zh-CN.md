# MyChat

[English](README.md) · **简体中文**

MyChat 是一款单人使用的聊天应用，对话和长期记忆保存在本机。换一个对话，之前确认过的偏好仍然可以用。展开回复下方的详情，就能看到这次发给模型的记忆、匹配原因，以及仍然可查的来源消息。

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

## 一条消息如何得到回复

| 环节 | 实现 |
| --- | --- |
| 选择模型 | [路由模块](src/mychat/providers/router.py)根据可用服务、请求复杂度和云端权限选择模型。[FastAPI 聊天接口](src/mychat/chat/router.py)通过 SSE 向浏览器推送流式事件。 |
| 检索记忆 | [记忆服务](src/mychat/memory/service.py)检查确认状态、有效期和隐私范围。供云端使用的检索会排除仅本地条目和边界类记忆。[词法检索](src/mychat/memory/retrieval.py)会把中文长词拆成相邻的双字组合。[向量检索](src/mychat/memory/vector_search.py)最多取 32 条语义匹配结果，与词法结果合并后最多保留 128 条候选。 |
| 记录本轮上下文 | [聊天服务](src/mychat/chat/service.py)用 SQLAlchemy 保存每轮回复引用的记忆。[网页端](src/mychat/web/app.js)展示匹配原因和引用条目后来的状态变化。[Service Worker](src/mychat/web/service-worker.js)缓存静态资源，发消息仍需连接后端。 |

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
