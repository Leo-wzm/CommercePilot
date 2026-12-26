# CommercePilot

**电商客服 Agent，支持带出处的政策问答、跨轮订单查询和需本人确认的售后操作。**

[快速启动](#快速启动) · [订单示例](#订单示例) · [运行机制](#运行机制) · [评测结果](#评测结果) · [开发与测试](#开发与测试)

> 顾客说「如果没发货就取消，已经发货就帮我查物流，别退款。」

CommercePilot 会先查订单。未发货时展示取消确认卡，已发货时直接返回物流，两条路径都排除退款。顾客换了一笔订单再说“继续办理”，系统会在目标不明确时追问订单号，避免把上轮的意愿套到另一笔订单上。

项目使用 Python、FastAPI 和 React。Docker 部署使用 PostgreSQL、Redis 和 Qdrant。订单、退款和人工工单均使用本地演示数据，不连接真实支付系统或外部客服平台。

## 快速启动

安装并启动 Docker Desktop，在 Windows PowerShell 中执行以下命令。演示模式无需 API 密钥，首次拉取镜像和安装依赖需要联网。

```powershell
git clone https://github.com/Leo-wzm/CommercePilot.git
Set-Location CommercePilot
.\scripts\start-docker.ps1 -LocalDemo -Offline
docker compose ps -a
```

也可以在 Linux 或 macOS 的项目根目录使用 Docker Compose。已有 `.env` 时保留原配置。

```bash
test -f .env || cp .env.example .env
docker compose -f docker-compose.yml -f compose.demo.yaml -f compose.offline.yaml up --build -d --wait --wait-timeout 360
```

当 `init` 显示 `Exited (0)`、`api` 显示 `healthy`，打开 **[本地应用](http://127.0.0.1:18064)**。前端与 API 由同一服务提供。可以用 [健康检查](http://127.0.0.1:18064/api/v1/health) 和 [就绪检查](http://127.0.0.1:18064/api/v1/ready) 排查启动问题。

- **首次运行**　`init` 负责数据库迁移、补齐演示数据和发布知识索引。初始化成功后它会退出。重启时保留数据卷，已取消的订单不会恢复为已付款。
- **查看日志**　运行 `docker compose logs --tail 80 init api`。用 `docker compose stop` 暂停，再次启动时沿用原来的参数。
- **模型配置**　`-Offline` 关闭外部模型、远程 MCP 和模型下载。没有本地权重时使用轻量检索。要体验真实模型，在本地 `.env` 中设置 `DEEPSEEK_API_KEY`，再运行 `.\scripts\start-docker.ps1 -LocalDemo`。真实调用可能产生费用。请勿将密钥填入前端或提交到 Git。
- **访问范围**　演示身份仅用于本机。已配置客户令牌时，服务优先验证令牌。配置项见 [环境变量模板](.env.example)。

## 订单示例

在首次初始化的演示库中，试着把同一个请求发给两笔不同状态的订单。

| 输入 | 预期行为 |
| --- | --- |
| `ORD10003如果没发货就取消，已经发货就帮我查物流，别退款` | 订单已付款，展示取消确认卡。可以撤销卡片，订单状态保持不变。 |
| `ORD10001如果没发货就取消，已经发货就帮我查物流，别退款` | 订单已发货，查询物流，跳过取消和退款。 |
| `帮我取消 ORD10003 和 ORD10001` | 存在两个目标，先请顾客明确要操作哪一单。 |
| `普通商品退货政策是什么` | 返回政策依据，点击引用可核对对应版本的条款。 |
| `ORD10002转人工` | 登记本地工单，刷新页面后可继续查看进度。 |

## 运行机制

```mermaid
flowchart TD
    U["顾客消息 / 确认操作"] --> S["ChatService · 身份、请求去重与会话租约"]
    S -->|新问题| C["解析目标、条件、否定和有效话题"]
    C --> P{"能直接确定业务步骤吗？"}
    P -->|能| B["读取订单并核对业务条件"]
    P -->|需要推理| A["Agent Loop · 意图、路由与工具预算"]
    A -->|查政策| K["固定知识版本，混合检索与证据核验"]
    A -->|调用工具| T["按任务和权限选择工具"]
    T --> B
    B -->|取消、退款、退货| H["保存待确认操作"]
    S -->|确认卡| V["复核归属、有效期和当前订单状态"]
    V --> D["事务提交业务结果和审计"]
    A -->|直接回复或拒答| R["返回本轮结果"]
    K --> R
    B -->|只读查询或澄清| R
    H --> R
    D --> R
```

| 设计问题 | 实现 |
| --- | --- |
| 如何控制模型调用？ | [Agent Loop](app/agents/loop.py) 优先处理可确定的任务，按需选择直接回复、单轮检索、多轮检索、工具调用或拒答。[调用预算](app/core/model_budget.py) 分开计算逻辑调用、重试、输入量和时间，为最终答复预留资源。 |
| “这单”和“刚才那个”指什么？ | [会话焦点](app/memory/focus.py) 跟踪当前对象、显式更正和失效条件。[上下文组装](app/memory/context.py) 按阶段选择历史与工具结果。订单状态需重新读取，历史摘要不能授予写入权限。 |
| 如何避免引用过期政策？ | [知识快照](app/retrieval/snapshots.py) 固定当轮知识版本。[混合检索](app/retrieval/hybrid.py) 使用 BM25 与向量召回、RRF 融合，按配置启用 BGE 重排。[证据核验](app/agents/nodes/faithfulness.py) 检查答案与所引条款是否一致。 |
| 模型能执行哪些动作？ | [6 类 Skill](app/skills/definitions) 配合 [工具目录](app/agents/tool_catalog.py) 约束候选。系统注册 [15 个业务工具](app/tools/factory.py)，另有 [MCP 适配器](app/mcp/runtime.py) 提供营业时间、仓库截单等查询。执行层再次核对权限。 |
| 重复点击会重复退款吗？ | [确认服务](app/services/actions.py) 默认保留提议 15 分钟。执行时使用服务端保存的参数，复核订单及商品状态，在事务中核对回执。重复请求可复用已经提交的结果。 |
| 刷新、断线或并发时怎么办？ | [会话运行时](app/services/session_runtime.py) 用租约协调不同进程。客户端凭原请求和幂等键[查询处理结果](app/services/turns.py)，恢复接口只读。 |

[聊天接口](app/api/routes/chat.py) 提供 `POST /api/v1/chat`、`POST /api/v1/chat/stream` 和 `POST /api/v1/chat/recover`。SSE 先发送执行进度，待答复确定后再分段返回文本及完整结果。

## 评测结果

使用冻结的合成案例、隔离数据库和明确的业务预期。模型评测使用 `deepseek-flash`，检索和交易正确性另用本地检索器、数据库记录与审计验证。

| 实验 | 结果 | 如何解读 |
| --- | --- | --- |
| [意图分类](eval/reports/persistent/deepseek/intent.json) | **109 / 112**（97.3%） | 独立题集，与提示示例无原句重合。 |
| [跨轮话题选择](eval/reports/persistent/deepseek/context.json) | **35 → 53 → 56 / 60** | 依次为只看当前问题、保留有效话题、再加入提前澄清规则。最后一项使用同批模型响应复算。 |
| [政策检索](eval/reports/persistent/signoff/cleanup.json) | **Precision@1 81.54% → 89.23%**，**Recall@3 96.15% → 100%** | 39 份政策、156 个片段、65 道题，比较 BM25 与混合召回加 BGE 重排。 |
| [多轮对话](eval/reports/persistent/deepseek/dialogue.json) | **78 / 78**，共 207 轮 | 核对引用、澄清、账户隔离和业务表变化。63 个场景调用模型，15 个由本地规则处理。 |
| [售后流程](eval/reports/persistent/deepseek/commerce.json) | **167 / 168** | 保留 E21 的失败判定。顾客切换订单后，系统先澄清，原用例预期直接展示旧单退货卡。 |
| [并发确认](eval/verify_concurrency.py) | **12 次确认，1 笔退款，1 条审计** | 两个服务实例处理同一业务的重复确认。 |

[评测说明](eval/README.md) 收录 11 组实验的样本、对照和限制。克隆后在浏览器中打开 [eval/results.html](eval/results.html)，可以按题目比较上下文策略、查看错例。各项实验分母不同，模型自检不能代替人工事实核验。

## 开发与测试

本地开发使用 Python 3.11 或 3.12、Node.js 24 和 npm。以下测试命令还需安装 uv。在项目根目录运行 `.\scripts\start-local.ps1`，打开 [开发服务](http://127.0.0.1:8000)。修改前端后加 `-RebuildWeb`。本地脚本读取 `.env`，启动前请核对数据库地址和模型配置。

```powershell
# 仅核验当前发布快照和归档报告，无需密钥或安装应用依赖
python -B eval/check_release.py

# 安装开发依赖，运行后端与前端测试
uv sync --locked --extra dev
.\eval\verify.ps1
```

要包含浏览器测试，给验证脚本加 `-Browser`。默认回归不会自动启用付费评测。真实模型测试需单独指定运行名和密钥文件，步骤见 [重新调用 DeepSeek](eval/README.md#重新调用-deepseek)。

[后端](app/) · [前端](frontend/src/) · [政策库](knowledge/) · [数据库迁移](alembic/) · [测试与评测](eval/)

## 参考与许可

工具循环和上下文管理参考 [learn-claude-code](https://github.com/shareAI-lab/learn-claude-code) 与 [Pi Agent Core](https://github.com/earendil-works/pi/tree/main/packages/agent)。

[MIT License](LICENSE) · Copyright © 2026 JEen-wang
