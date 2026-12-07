# RepoPilot

面向软件工程场景的**代码库与技术文档智能研发 Agent 系统**（基于 LangGraph + FastAPI + MCP v2 + 混合 RAG + SQLite 持久化 + Streamlit，免 Docker 本地可运行）。

## 核心架构

```mermaid
flowchart LR
    UI["Streamlit 交互前端<br/>(流式问答 / RAG对比 / HITL审批 / 监控)"] --> API["FastAPI 后端<br/>(SSE流式 / REST / Metrics中间件)"]
    API --> S["单 Agent ReAct<br/>(InjectedState + RemainingSteps熔断)"]
    API --> M["多 Agent 协同工作流<br/>(Planner -> Researcher -> Coder -> Reviewer -> HITL)"]
    S --> T["安全仓库工具 + 混合 RAG<br/>(AST/MD分块 + BM25 + 向量 + RRF)"]
    M --> T
    M --> DB["SQLite Checkpointer<br/>(断点持久化与重启恢复)"]
    T --> MCP["标准 MCP v2 Server<br/>(stdio 解耦复用)"]
```

## 核心特性

1. **工具安全与上下文保护**：严格防御路径穿越与软链接逃逸（`.resolve()` + `is_relative_to()`），`os.walk` 原地剪枝跳过噪音目录，`InjectedState("repo_root")` 从 Schema 层禁止 LLM 篡改仓库根目录，单次读取按行截断并拦截二进制文件。
2. **代码与文档混合 RAG 引擎**：Python AST 语法树按完整函数/类（含装饰器）切块并内置三层容错降级，Markdown 按标题切块；代码感知分词器（驼峰/下划线/中文双字）驱动 BM25 + Gemini Embedding 归一化向量检索 + RRF（$k=60$）融合，支持内存与磁盘两级缓存。
3. **标准 MCP v2 协议解耦**：基于官方 `mcp 2.3.0`（`MCPServer`）暴露 4 个只读与检索工具，支持 `stdio` 协议独立运行。
4. **多智能体协同与 Human-in-the-Loop（HITL）**：`Planner`（意图路由 `qa`/`edit`）→ `Researcher`（混合 RAG + 精读）→ `Coder`（生成标准 Git Unified Diff）→ `Reviewer`（AST 语法硬校验 + LLM 审查 + 自动打回自修订）→ `interrupt()` 挂起等待人工批准或拒绝，审批状态落盘 SQLite，服务重启后仍可经 `Command(resume=...)` 精确恢复。
5. **工程可观测性与离线量化评测**：内置 `/metrics` 延迟监控中间件（P95 延迟与最近链路轨迹）+ 30 题黄金评测集（[eval/run_eval.py](eval/run_eval.py)），全部 36 项自动化单测/集成测试可离线零成本运行。

## 离线混合检索评测结果（30 题实测）

在 `repopilot` `src/` 生产源码（86 个 AST/Markdown 切片，严格隔离 `tests/` 与 `eval/` 防数据泄漏）上使用 `models/gemini-embedding-001` 实测（详见 [eval/REPORT.md](eval/REPORT.md)）：

| 检索模式 | Hit@1 | Recall@3 | Recall@5 | MRR@5 | P50 延迟 (ms) | P95 延迟 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 纯 BM25 | 73.3% | 86.7% | 93.3% | 0.8056 | 0.6 | 1.0 |
| 纯向量 | 76.7% | 93.3% | 96.7% | 0.8583 | 0.1 | 0.3 |
| **混合 RRF** | 73.3% | **96.7%** | **100.0%** | **0.8583** | 0.8 | 1.4 |

> 在最具挑战的**纯中文语义问答（10 题）**子集上，混合 RRF 将 Recall@5 从纯 BM25 的 `80.0%`、纯向量的 `90.0%` 提升至 **`100.0%`**，MRR@5 从 `0.592` / `0.675` 提升至 **`0.725`**。

## 目录结构

```text
repopilot/
├── pyproject.toml                 # uv 依赖与 pytest / ruff 配置
├── .env.example                   # 环境变量模板
├── src/repopilot/
│   ├── config.py                  # Pydantic Settings 配置中心
│   ├── llm.py                     # Gemini 模型工厂（流式 + 超时/重试保护）
│   ├── tools/
│   │   ├── repo_tools.py          # 安全仓库只读工具（防路径穿越/剪枝/截断）
│   │   └── langchain_tools.py     # InjectedState 工具包装层
│   ├── rag/
│   │   ├── chunker.py             # Python AST & Markdown 结构感知分块器
│   │   ├── retriever.py           # 代码感知 BM25 + 向量 + RRF 混合检索引擎
│   │   └── store.py               # 内存 + 磁盘两级索引缓存管理
│   ├── mcp/
│   │   └── repo_server.py         # 标准 MCP v2 (MCPServer) stdio 服务端
│   ├── graph/
│   │   ├── state.py               # 单 Agent 状态定义
│   │   ├── agent.py               # ReAct 状态图（RemainingSteps 防死循环）
│   │   └── multi_agent.py         # Multi-Agent 协同 + AST 审查 + HITL interrupt()
│   ├── api/
│   │   ├── schemas.py             # 请求/响应 Pydantic 模型与多模态文本提取
│   │   ├── metrics.py             # 轻量级请求耗时与 P95 指标统计器
│   │   └── main.py                # FastAPI 服务（SSE / RAG / Workflow / Metrics）
│   └── ui/
│       └── app.py                 # 4 页签 Streamlit 演示界面
├── eval/
│   ├── golden_dataset.json        # 30 题黄金评测集（精确符号/纯语义/中英混合）
│   ├── run_eval.py                # 自动化离线评测脚本
│   └── REPORT.md                  # 实测评测报告
└── tests/                         # 36 项全链路单测与集成测试（零网络依赖）
```

## 快速启动

```powershell
# 1. 安装依赖（Python 3.12）
python -m uv sync --python 3.12

# 2. 复制并配置环境变量（填入 GOOGLE_API_KEY）
Copy-Item .env.example .env

# 3. 窗口 1：启动 FastAPI 后端（http://127.0.0.1:8000/docs）
python -m uv run uvicorn repopilot.api.main:app --host 127.0.0.1 --port 8000

# 4. 窗口 2：启动 Streamlit 前端（http://localhost:8501）
python -m uv run streamlit run src/repopilot/ui/app.py --server.headless true

# 5. 运行测试、代码检查与离线评测
python -m uv run pytest -v
python -m uv run ruff check src tests eval
python -m uv run python eval/run_eval.py

# 6. 独立启动标准 MCP Server（stdio）
python -m uv run python -m repopilot.mcp.repo_server --repo-root .
```
