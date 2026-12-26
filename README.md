# CommercePilot

电商客服 Agent，支持政策问答、订单与物流查询、售后申请、人工工单和确认记录。页面与 API 由同一服务提供。订单、支付和工单使用本地演示数据。

## Windows 快速启动

在项目根目录打开 PowerShell，启动 Docker Desktop 后执行以下命令。

```powershell
.\scripts\start-docker.ps1 -LocalDemo -Offline
docker compose ps -a
```

等 `init` 显示 `Exited (0)`、`api` 显示 `healthy`，打开 [本机应用](http://127.0.0.1:18064)。可以先问“查一下 ORD10003 的物流”。

- 脚本只在缺少配置时用 [.env.example](.env.example) 生成 .env。配置过客户令牌时优先校验令牌。请勿提交 .env 或将演示服务暴露到公网。
- `-Offline` 关闭外部模型、远程 MCP 和模型权重下载。没有本地权重时使用降级路径。首次构建镜像仍可能需要网络。去掉该参数后，已有密钥可能产生费用。
- 用 `docker compose logs --tail 80 init api` 查看日志，用 `docker compose stop` 暂停。重新启动时沿用原参数。请保留数据卷。

## 本地开发

使用 Python 3.11 或 3.12 和 Node.js 24。运行 `.\scripts\start-local.ps1`，打开 [本地开发服务](http://127.0.0.1:8000)。前端有改动时加 `-RebuildWeb`。本地模式沿用 .env 中的服务地址和密钥，请先核对数据库与模型配置。

- [app](app) 和 [frontend/src](frontend/src) 为后端、前端源码。[knowledge](knowledge) 是运行时政策库，[alembic](alembic) 保存数据库迁移。
- [eval](eval/README.md) 集中管理测试、评测、数据集和历史结果。[离线结果页](eval/results.html) 可直接在浏览器打开。

参考实现和致谢见 [learn-claude-code](https://github.com/shareAI-lab/learn-claude-code)、[Pi Agent Core](https://github.com/earendil-works/pi/tree/main/packages/agent)。保留原有 MIT 授权与代码归属。
