# EnterpriseAgent | 统一版

企业知识库与 IT 支持智能体。原 v0–v3 已合并到唯一的 `src/enterprise_agent`，保留原数据集、Web 控制台、FastAPI、LangGraph、Qdrant、SQLite、OTLP 和历史评估报告。不会自动创建工单：用户必须明确提出并点击审批。

## 启动（Docker）

```bash
cp .env.example .env
docker compose up -d --build
```

访问 http://localhost:8000 和 http://localhost:8000/docs。默认 `local` Hash Embedding + BM25 + RRF，无须模型 API。**完整语义检索配置**：在 `.env` 修改 `EMBEDDING_PROVIDER=pretrained`、`EMBEDDING_MODEL=bge-small-zh-v1.5`、`RERANK_ENABLED=true`，再启动。首次需下载 ONNX 权重（不含于 ZIP），模型缓存存入 Docker volume。OpenAI-compatible LLM 可选：`LLM_PROVIDER=openai`、`LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`。如使用 OpenAI embedding，配置相应模型名和维度。不同 embedding 配置使用不同 collection，原 collection 不会删除；原自建文档需重新导入，默认 seed 自动初始化。

本地开发：启动 Qdrant 1.12.x，创建 Python 3.11+ venv，安装 `requirements.txt` 和 `requirements-dev.txt`，设置 `PYTHONPATH=src`（Windows PowerShell 用 `$env:PYTHONPATH='src'`），运行 `uvicorn enterprise_agent.main:app --reload`。本地默认 Qdrant 地址为 localhost:6333；不要将 Docker 内部主机名用于本地进程。

## 四项升级

| 方向 | 代码 | 实现 |
|---|---|---|
| Durable Workflow + HITL | `workflow.py`, `tickets.py`, `agent.py` | 持久化请求/审批、显式建单策略、事务内建单及审计、并发幂等、状态更新 CAS、失败请求重试 |
| Adaptive Agentic RAG | `knowledge.py`, `retrieval.py`, `embeddings.py`, `rerankers.py` | BGE/Hash、BM25、RRF、可选 Cross-Encoder，有限轮次查询拆解/改写及证据标题扩展，文档版本和有效期过滤 |
| Context Engineering + Corrective RAG | `workflow.py`, `agent.py` | 最近四轮、历史摘要和相关用户记忆；跟进问题改写；检索不足再检索、逐字证据校验、无证据时拒答 |
| Trajectory Evaluation | `evaluation.py`, `observability.py`, `scripts/evaluate_trajectory.py` | 每次完成的 graph 轨迹持久化、规则评估、用户反馈、失败运行筛选，原 OTLP/LangSmith 集成保留 |

## 核心 API

- `POST /api/chat`：传 `query`, `session_id`, `request_id`, `requester`, `auto_create_ticket`, 可选 `as_of` (YYYY-MM-DD)。`auto_create_ticket=true` 只允许生成待审批请求，不会自动创建工单。请求重试复用同一 session/requester/request_id。
- `GET /api/approvals?session_id=...&requester=...`：查询待审批；`POST /api/approvals/{id}/decision`：`{"session_id":"...","requester":"...","approve":true}`。相同审批重放返回同一工单，拒绝后不允许改为批准。
- `POST /api/documents`：可传 `version`, `valid_from`, `valid_to`；时间为左闭右开。无生效日期文档不能用作历史日期证据。为不同版本显式维护有效期，避免重叠；系统不自动推断生效日期。
- `POST /api/search`：可传 `as_of`；`GET /api/documents` 查看文档版本。
- `GET /api/evaluation`：规则检查、轨迹和反馈；`POST /api/runs/{run_id}/feedback`：提交 `session_id`, `requester`, `helpful`, 可选 `resolved`。
- 原 `/api/traces`, `/api/agent/graph`, `/api/tickets`, `/api/dashboard` 保留。手动工单 API 是独立管理入口，不属于 Agent 自动审批路径。

## 测试和评估

```bash
pytest -ra
python scripts/evaluate_retrieval.py --profile local --output-dir result/local
python scripts/evaluate_retrieval.py --profile bge --output-dir result/bge
python scripts/evaluate_retrieval.py --profile bge-rerank --output-dir result/bge-rerank
python scripts/evaluate_trajectory.py --db data/enterprise.db
```

检索脚本用独立内存 Qdrant 和原 Bank RAG 450 案数据，生成新的结果。不同 profile 是配置，而非多个项目版本。原 v3 结果放在 `historical_result/`，历史对比在 `docs/HISTORICAL_BENCHMARKS.md`；它们不是统一版的新指标。

详见 [升级与验收说明](docs/UPGRADE.md) 和 [本次测试记录](docs/TEST_RESULTS.txt)。当前默认配置已通过 26 项测试及 Docker + Qdrant 冒烟验证；完整 BGE/Cross-Encoder 权重和外部 LLM 仍需在配置凭据后验证。当前不是生产级部署：系统无认证和 RBAC，session/requester 仅为逻辑作用域；必须限制服务访问或接入认证授权后才可用于真实企业数据。
