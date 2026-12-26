# CommercePilot 评测入口

直接打开 [离线结果页](results.html) 查看本轮结果、对照组与错例。需要核对数字时，先看 [验收汇总](reports/persistent/signoff/cleanup.json)，再点下表里的逐题记录。上述操作均不联网。

## 本次验收

使用 `deepseek-flash`、冻结的合成样本和临时数据库。11 组共计 **4,495 次真实响应**，共 1,596,929 个输入 token 和 187,181 个输出 token。一次对话可发出多次请求，也可能全程走本地规则。不同任务的分母不能相加计算总准确率。

| 场景与记录 | 样本 | 本轮结果与判定口径 |
| --- | --- | --- |
| [意图分类](reports/persistent/deepseek/intent.json) | [开发集](dataset/intent_100.jsonl) 100 题，[独立集](dataset/intent_final.jsonl) 112 题 | 开发集三版提示词分别答对 88、90、97 题，第三版加规则后为 99。开发集中 15 题与示例重合。独立集无原句重合，答对 **109/112**。 |
| [上下文](reports/persistent/deepseek/context.json) | [开发](dataset/topic_dev.jsonl) 42、[挑战](dataset/topic_challenge.jsonl) 36、[最终](dataset/topic_final.jsonl) 60 | 仅当前问题答对 68 题，附带最近 4 条消息答对 109 题，保留所有用户消息答对 111 题，按有效话题消解指代答对 118 题。把应澄清的问题提前分流后，结合模型结果离线复算为 **131/138**，最终集由仅当前问题的 **35/60** 提升到 **56/60**。只评估政策主题选择。 |
| [工具首步](reports/persistent/deepseek/tools.json) | 45 条开发、[60 条盲测](dataset/tool_boundary_transfer.jsonl) | 开发集按预设规则保留原策略。盲测原策略 39，显式停止提示 45，限制候选 38。强制进入工具选择环节，仅对提议评分。原策略出现 1 次应停却提议查单，未派发工具。 |
| [前缀与目录](reports/persistent/deepseek/prefix.json) | [45 题](reports/persistent/real-kv/inputs/kv-blind.json) × 3 | 原方案和精简目录加步骤引导的输入分别为 47,775、39,246 tokens。只调整步骤位置时，两组缓存命中占比均为 **77.61%**。本轮没有观察到纯布局收益。 |
| [多轮政策与账户](reports/persistent/deepseek/dialogue.json) | [78 场景](dataset/policy_dialogue.jsonl)，207 轮 | **78/78** 满足目标，63 例用模型，15 例本地处理。核对引用、澄清、账户隔离和业务表变化。其中 5 轮触发政策核验兜底。该分数不代表每句话都正确。[离线对照](reports/persistent/signoff/dialogue-offline.json)保留逐轮明细。 |
| [售后交易](reports/persistent/deepseek/commerce.json) | [开发](dataset/aftersale_dev.jsonl) 76、[留出](dataset/aftersale_holdout.jsonl) 44、[挑战](dataset/aftersale_challenge.jsonl) 48 | **167/168** 通过，留出与挑战通过 44/44、48/48。167 例由本地规则处理，1 例调用模型。没有错发确认卡或未授权写入。 |
| [售后办理意愿](reports/persistent/deepseek/speech.json) | 493 条，179 条应办、314 条应暂缓 | 实测正反选项 986 次，原响应回放到四条流程。规则、单次复核、双次复核分别正确出卡 50、82、58 次，均无误发。候选一律放行的对照误发 10 次。默认关闭办理意愿的模型复核。 |
| [生成与纠错](reports/persistent/deepseek/generation.json) | [65 题](dataset/rag_eval.jsonl) | 无检索、混合检索、加纠错分别有 8、63、65 条回答通过证据自检。纠错后 **64/65** 命中全部预设关键词。固定使用前 5 个融合检索片段，与下方重排序实验分开。 |
| [证据核验](reports/persistent/deepseek/grounding.json) | 258 对，共 516 条断言 | **506/516** 判断正确。拦下 250 条错误断言，漏过 8 条，误拦 2 条正确断言。 |
| [政策缺口](reports/persistent/deepseek/policy.json) | [80 题](reports/persistent/llm-study/external-queries.jsonl) × 3 | 综合生成 58、收窄证据 58、引导生成 63。引导方案在缺材料题从 26/40 到 37/40，在可答题从 32/40 降至 26/40，整体配对检验 p≈0.46。生成与评分使用同一模型，仍以综合生成为默认。 |
| [聊天服务](reports/persistent/deepseek/e2e.json) | [16 题](dataset/e2e_eval.jsonl) | 7 例调用模型，9 例本地处理。拒答行为 16/16，需关键词的 11/11。5 条工具相关题通过输出特征检查。实际执行另查数据库与审计。 |

以[第 F14 题](results.html#workbench)为例，顾客先说定制杯上的名字填错，接着问“多久之内还能改？”只看末句会选“修改地址与改派”，保留有效话题后选对了“定制商品售后补充”。在 F10 换绑手机号这一题，最近四条消息选对了，按有效话题选择反而要求澄清。可在结果页切换题目并比较五种方案。

### 复查结果与例外

- [检索与并发](reports/persistent/signoff/cleanup.json)使用 PostgreSQL、Redis、Qdrant 和本地 BGE。39 份政策共 156 段。65 题按文档去重，BM25 与混合召回加重排的 Precision@1 分别为 **81.54% 和 89.23%**，Recall@3 为 **96.15% 和 100%**，MRR 为 **0.896 和 0.946**。双实例对同一业务发起 12 次确认，产生 1 笔退款、1 条审计。
- [会话迁移](session/session_transfer.py)在额外的 24 条会话中，历史对照通过 13 条，当前版本通过 24 条。[按订单商品核对授权](retail/consent_study.py)覆盖了从提议到确认之间订单发生变化的 24 种情况，通过数从 12 提升到 24。两项测试直接核对会话和数据库状态。
- [E21](dataset/aftersale_dev.jsonl) 预期查完另一单物流后直接弹出旧单的退货卡。现行[跨单回归](tests/integration/test_order_resumption.py)要求先澄清，重复原话、查询另一单、切换政策话题都不能替代选单。保留原题的失败判定。明确原单号或选中原服务单后可继续。
- [r021](dataset/rag_eval.jsonl) 的固定五段实验遗漏“进液”条款。应用在已命中通用保修政策时，从同一发布版本补找唯一匹配的范围条款。真实 API 另测了进水、落水、进液和工艺缺陷。离线模式还验证了同时问期限与范围时的两条引用。保留原对照成绩。
- [流式接口复查](reports/persistent/signoff/cleanup.json)覆盖意图错题、结束售后和会员咨询。补测使用应用内 ASGI 请求，检查答案拼接、断线后查询和数据表。排班问题现在直接采用工具结果。对此类补测不更新原意图分数。

## 目录与运行

`tests/`、`frontend/` 存放后端与前端测试。`dataset/` 是题集，`fixtures/` 中有 4 个带哈希校验的历史对照 ZIP 和 1 份[首轮观测记录](fixtures/first-observation.json)。按主题查阅 `session/`、`knowledge/`、`answers/`、`retail/`、`speech/`、`models/` 和 `baselines/`。`acceptance/` 是真实模型验收入口。

`reports/persistent/deepseek/` 保存本轮 11 份原始报告。`reports/persistent/signoff/cleanup.json` 关联本次测试、账本统计和复核记录。其余历史报告保留原实验条件，旧文件名中的 final、release 或 current 仅代表当时版本。`eval.runner` 的本次输出会写入 `.tmp/reports/`。部分历史脚本使用 `--save` 时会写入归档，复查已有结果时请使用其只读选项。

以下命令均从项目根目录运行。核对交付文件和报告只需 Python 3.11+，无需 API 密钥。校验依据是本版交付清单，后续修改源码、文档或数据会提示差异。

```powershell
python -B eval/check_release.py
```

本地回归默认不开启付费请求。准备 uv、Python 3.11 或 3.12 和 Node.js 24 后执行以下命令。浏览器测试可选，需要本机安装 Edge 或 Playwright Chromium。

```powershell
uv sync --locked --extra dev
# 运行后端和前端回归。若需同时测试浏览器，可以设置 $env:E2E_CHANNEL = "msedge" 并给下行加 -Browser
.\eval\verify.ps1
.\.venv\Scripts\python.exe -m eval.runner --task all
```

- `-Integration` 需要单独的 `TEST_POSTGRES_URL` 和 `TEST_QDRANT_URL`。完整的双实例服务验收使用 [独立配置](compose.verify.yaml)，需预建应用镜像和含 BGE 权重的只读模型卷。该组会操作演示订单，请勿在日常实例上运行。常规离线评测允许降级，不能代替本轮真实 BGE 检索成绩。
- 历史对比可独立运行 `python -m eval.session.session_transfer --stage extra-t0` 和 `--stage extra-release`，以及 `python -m eval.retail.consent_study --stage line-first` 和 `--stage line-recheck`。请使用已安装依赖的解释器。完整旧版对照 `eval.retail.aftersale_study --baseline` 及会话迁移的非 extra 阶段另需同级历史项目目录 `project_2_6.3`。

## 重新调用 DeepSeek

**会产生费用**。只需查数字时，请打开离线结果页。实测时将密钥单独放在项目外的文本文件中，替换下面两个路径。每组可只保留需要测的阶段名。第二组要求模型目录下已有 `bge-small-zh-v1.5` 和 `bge-reranker-base` 两个完整子目录。

```powershell
$keyFile = 'D:\secrets\provider.txt'
$modelRoot = 'D:\models\local'
$run = Get-Date -Format 'yyyyMMdd-HHmmss'
uv sync --locked --extra dev --extra rerank
.\.venv\Scripts\python.exe -m eval.acceptance --execute --key-file $keyFile --run "core-$run" prefix intent context commerce tools policy grounding speech
.\.venv\Scripts\python.exe -m eval.acceptance --execute --key-file $keyFile --models $modelRoot --run "bge-$run" dialogue generation e2e
```

- [计数和续跑](acceptance/meter.py)按 `.tmp/acceptance/<run>/` 独立保存响应与用量。中断时沿用原来的运行名和输入环境，只有请求体、样本及出现次数都相同的成功响应才能复用。不要重新生成 `$run`。更换代码或题集时使用新名。每个运行目录最多记录 6,200 次尝试，另有基于 token 的保守预算检查，不能替代供应商账单。
- [多轮评测](acceptance/dialogue.py)会从同一发布语料计算临时库初始版本号，防止工具结果里的随机版本号干扰续跑。仅这组隔离评测使用固定版本，日常服务依旧独立发布。
- 本轮在交付代码上用本地账本断网回放，检查了所有请求摘要、响应次数和逐题分数。耗时等易变字段不参与比对。交付包包含逐题成绩、调用量和回放核对值，省略含模型响应的临时 SQLite。离线校验能核对文件和报告内部一致性，无法独立证明供应商账单，也不保证下一次生成相同答案。
- 上表只计各阶段最终有效批次。调试、复跑与 4 组流式诊断另列，流式诊断有 71 次响应。全部临时账本共记录 14,451 次已验证响应和 6 次中断，包含上表中的 4,495 次。统计范围见汇总的 `ledgers`。模型自检通过率和预设关键词命中率都不能当作线上无幻觉率。
