# MyChat 运维手册（Windows 11 + Docker Desktop / WSL2）

## 1. 日常启动与停止

### Docker Compose（推荐）

```powershell
docker compose up -d --build        # 启动（自动先跑 migrate 再起 api）
docker compose ps
docker compose logs -f api
docker compose down                 # 停止，数据卷保留
```

### 手动运行

```powershell
alembic upgrade head                # 迁移到最新版本
uvicorn mychat.app:create_app --factory --host 127.0.0.1 --port 8000
```

健康检查：

- `GET /health/live`：进程存活
- `GET /health/ready`：数据库就绪（含迁移后验证）

## 2. 备份

`scripts/backup.ps1` 的行为：

- 必须显式传入 `-Destination`（已存在会拒绝，避免覆盖旧备份）
- 通过 postgres 容器的 `/backups` 挂载（映射到仓库 `backups/`）执行 `pg_dump -Fc --no-owner`
- 临时文件按 UTC 命名，成功后原子 `Move-Item` 到目标路径
- 永不删除旧备份、永不打印凭据或数据内容

```powershell
.\scripts\backup.ps1 -Destination D:\backups\mychat-20260811.dump
```

建议对备份目录启用 Windows ACL（仅当前用户）与 BitLocker；备份介质应离线保存一份。备份后顺序：backup -> migrate -> verify（跑 `docker compose run --rm migrate` 后检查 `/health/ready`）。

## 3. 恢复

`scripts/restore.ps1` 的行为：

- 默认 dry-run，只打印计划，不做任何修改
- 必须 `-Apply` 才执行；执行前要求输入目标数据库名确认
- 要求 API 已停止（检测 `/health/ready`，ready 时拒绝）
- 使用 `pg_restore --clean --if-exists --no-owner`，绝不删除 Docker 卷或目录
- 恢复完成后自动跑一次 migrate 到 head，并提示验证 `/health/ready`

```powershell
docker compose stop api
.\scripts\restore.ps1 -BackupPath D:\backups\mychat-20260811.dump -Apply
```

## 4. 迁移

- 手动：`alembic upgrade head`（需先启动 PostgreSQL）
- Compose：`docker compose run --rm migrate`
- 迁移脚本在 `migrations/`；`env.py` 的数据库地址一律来自 `Settings().database_url`（环境变量），`alembic.ini` 中的值仅作离线占位

## 5. 远程访问（Tailscale Serve，Windows 主机）

Compose 只监听 `127.0.0.1:8000`。远程访问通过主机上的 Tailscale 发布：

```powershell
tailscale serve --bg 8000          # 把本机 8000 发布到 tailnet
tailscale serve status
tailscale serve --bg=false 8000    # 撤销
```

安全要求：

- tailnet ACL 只放行你自己的账号 / 设备，默认拒绝他人访问
- 禁止 Funnel：不要执行 `tailscale funnel`，不要把服务暴露到公网
- 不要在云服务器上部署反向代理指向本服务
- 吊销访问：撤销 serve 或 `tailscale down`，并更新 ACL

## 6. 外部客户端（Big-AGI）

- Big-AGI 保持独立部署，不 vendored、不转发其代码
- 只通过 OpenAI 兼容端点对接：`http://127.0.0.1:8000/v1/chat/completions`（远程则用 tailnet 地址）
- 在 Big-AGI 配置 OpenAI 兼容 base URL 指向 MyChat 的 `/v1`
- 绝不向 Big-AGI 提供数据库、Neo4j 或云模型密钥；Big-AGI 只拿到 API 能力

## 7. 可选 graph profile（Neo4j，未来知识图谱）

```powershell
docker compose --profile graph up -d
```

- `graph` 不是 API 的就绪依赖，停止它不影响 PostgreSQL 数据真源
- 默认 `NEO4J_AUTH=neo4j/change-me`，启用前必须改为强口令
- 仅在内网 / tailnet 使用，不暴露端口

## 8. 安全基线

- 密钥只通过环境变量注入，compose 无可用默认值（`MYCHAT_DB_PASSWORD` 必填）
- `.env`、`*.db`、`backups/` 均被 git 忽略
- 日志、健康检查、SSE 错误、静态页面不输出密钥（见 `tests/security/test_secret_redaction.py`）
- 定期运行 `python scripts/secret_scan.py` 检查已跟踪文本文件
