# MyChat

[English](README.md) · [简体中文](README.zh-CN.md)

MyChat 是一个面向单用户的本地优先聊天应用，支持跨会话记忆。展开回复下方的上下文，可以查看当轮带入的记忆、匹配方式，以及仍可访问的来源消息。

## 安装和运行

Compose 会启动 PostgreSQL 16、执行 Alembic 迁移，并在主机 `127.0.0.1:8000` 提供 API。

1. 将 [`.env.example`](.env.example) 复制为 `.env`，填写自己的 `MYCHAT_DB_PASSWORD` 及可用的模型配置，例如 `MYCHAT_DEEPSEEK_API_KEY` 或 `MYCHAT_KIMI_API_KEY`。`.env` 仅保存在本机。
2. 运行 `docker compose up -d --build`。
3. 检查 `GET /health/ready`，打开[应用](http://127.0.0.1:8000/)或 [API 文档](http://127.0.0.1:8000/docs)。

手动运行时，先用 Python 3.12 或更新版本创建虚拟环境，执行 `python -m pip install -e .`。在同一个终端环境中设置 `MYCHAT_DATABASE_URL`，指向自己管理的 PostgreSQL，并导出模型配置。执行 `python -m alembic upgrade head`，再运行 `python -m uvicorn mychat.app:create_app --factory --host 127.0.0.1 --port 8000`。Python 配置读取环境变量，不会自动载入 Compose 的 `.env` 文件。

手动接入本地模型时，开启 `MYCHAT_LOCAL_LLAMA_ENABLED`，通过 `MYCHAT_LOCAL_LLAMA_BASE_URL` 指定服务，使用已安装的模型名设置 `MYCHAT_LOCAL_LLAMA_UPSTREAM_MODEL`。语义召回可用 `MYCHAT_EMBEDDING_MODEL` 和 `MYCHAT_EMBEDDING_BASE_URL` 单独配置，和聊天路由独立。详见[配置示例](.env.example)和[运维手册](docs/operations.md)。

## 技术栈与验证

| 模块 | 实现 |
| --- | --- |
| 接口与推理 | FastAPI、Uvicorn 和 SSE 提供流式聊天。服务适配层处理本地与云端请求。 |
| 记忆 | SQLAlchemy 保存记忆版本和当轮引用，Alembic 管理迁移。检索包含词法候选和可选的语义候选。 |
| 网页 | 使用 HTML、CSS 和 JavaScript。Service Worker 缓存静态界面，聊天仍需要后端服务。 |

先在虚拟环境执行 `python -m pip install -e ".[test]"` 安装测试依赖。完整测试需要 Node.js 执行网页相关的 JavaScript 用例。在仓库根目录运行下列命令。

```sh
python -m pytest -q
python scripts/eval_memory_lifecycle.py
python scripts/eval_response_context.py --details
```

可用 `python scripts/demo_portfolio.py --sample --port 8025` 作本机启动检查。这条命令使用脚本回复与临时 SQLite 数据库，仅监听回环地址，无需 API 密钥。

回放使用合成对话和脚本模型验证保存、召回、修订和当轮控制。它们没有衡量真实模型的回复质量。独立的[检索基准](scripts/eval_memory_scale.py)可生成合成记录并接入嵌入服务或 ONNX 模型目录，计时不含回复生成和语音处理。

## 数据范围与许可

所附服务面向单用户本机使用，请保持回环地址监听。启用云端聊天、语音、图像识别或位置查询前，请检查对应配置和数据去向。删除一条独立记忆后，原聊天消息和其他独立保存的记录仍可能存在。

仓库包含源码、脚本演示及合成测试数据。第三方声明见[依赖来源与许可说明](docs/licenses.md)。项目目前未采用开源许可证。
