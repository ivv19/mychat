# 依赖来源与许可说明

## 项目许可证

本项目尚未选择开源许可证；在用户明确选定之前，不假定任何许可证，不添加 LICENSE 文件。

## 运行时依赖

| 包 | 用途 | 上游许可证 |
| --- | --- | --- |
| fastapi | Web 框架 | MIT |
| uvicorn | ASGI 服务器 | BSD-3-Clause |
| pydantic / pydantic-settings | 配置与校验 | MIT |
| pydantic-ai | 模型抽象 | MIT |
| sqlalchemy | ORM | MIT |
| alembic | 数据库迁移 | MIT |
| asyncpg | PostgreSQL 驱动 | Apache-2.0 |
| httpx | HTTP 客户端 | BSD-3-Clause |
| tzdata | 时区数据 | Apache-2.0 |

测试依赖：pytest（MIT）、pytest-asyncio（Apache-2.0）、aiosqlite（MIT）。

## 容器镜像

- `python:3.12-slim`：Python 软件基金会许可证
- `postgres:16-alpine`：PostgreSQL License
- `neo4j:5-community`（仅可选 graph profile）：GPLv3 社区版

## 第三方思路与边界

- Big-AGI：本仓库不转发、不 vendored 其代码；仅通过 OpenAI 兼容 API 对外对接，且只暴露 MyChat 自己的 `/v1` 端点
- Ombre / Operit：相关设计思路在自有文档中总结后，以原创接口与实现呈现；除非后续审计明确授权复制，否则不复制其代码
- 各上游许可以 PyPI / 官方仓库实际发布的 LICENSE 为准，本表仅为来源记录

## 界面素材 / UI assets

- 界面图标来自 Lucide Static 0.468.0，许可与原始版权声明保留在 [symbols.svg](../src/mychat/web/symbols.svg) / Lucide symbols are bundled with their license and copyright notice in the linked SVG.
- 发布版在手机和桌面共用项目生成的房间背景 / The release uses the project's generated room artwork on both mobile and desktop.
