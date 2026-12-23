<div align="center">

# CommercePilot

**面向订单履约与售后场景的电商客服 Agent**

Python · FastAPI · React · SQLAlchemy · Adaptive RAG

[体验一笔订单](#体验一笔订单) · [运行路径](#运行路径) · [本地启动](#本地启动) · [回归测试](#回归测试)

</div>

> “ORD10003 如果没发货就取消，已经发货就查物流，别退款。”

这句话包含两个互斥分支和一个明确的禁止项。CommercePilot 先核对当前订单，再决定哪些步骤可以立即执行、哪些需要用户确认。对商品政策和优惠规则，系统从同一版知识库检索依据并返回引用。

## 体验一笔订单

使用本地演示数据，在同一会话里依次操作。下面的流程无需实际确认取消。

| 操作 | 应看到的行为 |
| --- | --- |
| 发送上面的请求 | 已付款未发货的订单生成取消确认卡，订单状态保持不变 |
| 撤销卡片，再查询进度 | 操作提议显示已撤销，原订单仍然有效 |
| 输入「查一下 ORD10001 的物流」 | 会话切换到已发货的另一笔订单 |
| 输入「这单没发货就取消，发货了就查物流，别退款」 | 返回物流，跳过取消，排除退款 |

## 运行路径

```mermaid
flowchart LR
    A[用户消息] --> B[身份校验与请求去重]
    B --> C[恢复任务与订单上下文]
    C --> D{请求类型}
    D -->|业务办理| E[查询订单与规则校验]
    E -->|需要授权| F[保存限时确认卡]
    F -->|用户确认| G[重查状态并执行事务]
    D -->|知识咨询| H[工具循环与混合检索]
    H --> I[核对回答与引用]
    G --> J[保存回执与会话状态]
    I --> J
    E -->|只读查询| J
```

| 工程问题 | 实现与源码 |
| --- | --- |
| 换单后，“这单”指哪一笔？ | [任务解析](app/core/task.py) 和 [上下文组装](app/memory/context.py) 结合显式订单号、指代与否定条件。请求入口见 [ChatService](app/services/chat_service.py)。 |
| 确认卡被重复点击怎么办？ | [确认执行](app/services/actions.py) 复用已保存的参数，默认 15 分钟内有效。提交前重查业务状态，事务内保存执行结果和审计记录。 |
| 模型可以调用哪些工具？ | [Agent 循环](app/agents/loop.py) 根据工具返回继续决策，[权限检查](app/tools/permissions.py) 按阶段限制可执行操作。 |
| 知识更新时怎样避免引用错版？ | [混合检索](app/retrieval/hybrid.py) 结合关键词与向量召回。[索引快照](app/retrieval/snapshots.py) 固定当轮版本，[证据复核](app/agents/nodes/faithfulness.py) 检查回答依据。 |

## 本地启动

准备 Python 3.11 或 3.12、Node.js 24 和 npm。在 Windows PowerShell 中运行以下命令。

```powershell
git clone https://github.com/Leo-wzm/CommercePilot.git
cd CommercePilot
.\scripts\start-local.ps1
```

脚本创建虚拟环境、安装依赖、构建前端并初始化示例订单。打开 [localhost:8000](http://127.0.0.1:8000)。初次安装需要联网。

默认启动使用轻量 Hash 向量。未配置模型密钥时可体验确定性业务流程。要使用模型工具循环，请在本地 `.env` 中填写 `DEEPSEEK_API_KEY` 并重启。真实调用可能产生费用。演示身份仅供本机使用。

## 回归测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/unit tests/integration
```

建议从 [并发确认与失败回滚](tests/integration/test_persisted_actions.py)、[跨轮上下文](tests/integration/test_session_context.py) 和 [知识版本切换](tests/integration/test_knowledge_versions.py) 读起。部分集成测试需要额外服务。

---

本项目基于 [Adaptive-rag](https://github.com/JEen-wang/Adaptive-rag) 开发，保留原作者的 [MIT 许可与版权声明](LICENSE)。
