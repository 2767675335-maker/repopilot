# RepoPilot

面向 Python 后端 / AI Agent 工程实践的**智能研发代码库与技术文档助手**（从零架构、按里程碑迭代、免 Docker 本地可跑）。

## 技术栈

- **编排与状态持久化**：LangGraph (`StateGraph`, `RemainingSteps`, `interrupt()`) + SQLite (`AsyncSqliteSaver`)
- **后端服务**：FastAPI + Uvicorn + SSE 流式输出 + Pydantic v2
- **模型接入**：Google Gemini (`langchain-google-genai`)
- **工具与检索（后续里程碑）**：自定义 MCP Server (`FastMCP` + `langchain-mcp-adapters`)、混合 RAG（BM25 + 向量检索 + RRF 融合）
- **演示前端与评测**：Streamlit 轻量演示页 + 离线自动化评测集（Recall@K / 引用准确率 / P95 TTFT / Token 成本）

## 项目结构

```text
repopilot/
├── pyproject.toml              # 依赖与 pytest / ruff 配置
├── .env.example                # 环境变量模板
├── src/repopilot/
│   ├── config.py               # Pydantic Settings 配置中心
│   ├── llm.py                  # Gemini 模型工厂
│   ├── tools/
│   │   └── repo_tools.py       # M1: 安全仓库只读工具（防路径穿越）
│   ├── graph/
│   │   └── state.py            # LangGraph 状态定义
│   └── api/
│       └── main.py             # FastAPI 入口（/health, M1: /chat & /chat/stream）
└── tests/
    └── test_health.py          # 基础单测
```

## 5 阶段开发里程碑

- **M0（已完成）**：最小工程骨架、`uv` + Python 3.12 隔离环境、`pytest` / `ruff` 基线与 Gemini 连通性验证。
- **M1（单 Agent + 状态持久化 + SSE 流式服务）**：
  - Task 1.1：实现 `repo_tools.py`（路径穿越防护、忽略噪音目录、行号读取与正则搜索）+ 单元测试。
  - Task 1.2：构建 LangGraph ReAct 状态图（工具绑定、`RemainingSteps` 防死循环、强制文件路径与行号引用）。
  - Task 1.3：在 FastAPI 中接入 `AsyncSqliteSaver`，实现 `POST /chat` 与 `POST /chat/stream` SSE 流式接口。
- **M2（混合 RAG 检索引擎）**：Markdown / Python AST-aware 分块 + BM25（符号/报错精确匹配）+ 向量检索 + RRF 融合 + 引用溯源。
- **M3（Multi-Agent + 自定义 MCP Server + HITL 人工审批）**：将仓库工具封装为标准 MCP Server；升级为 `Planner → CodeResearcher / DocRetriever → PatchReviewer` 多智能体编排；改文件前通过 `interrupt()` 挂起等待人工审批。
- **M4（Streamlit 轻量前端 + 可观测性）**：流式输出、工具调用折叠卡片、HITL 审批按钮、链路耗时与 Token 统计。
- **M5（离线量化评测体系 Eval）**：构造 30+ 真实代码库问答/排障测试集，量化对比单 Agent vs Multi-Agent、纯向量 vs 混合检索的召回率、准确率、延迟与成本。

## 常用命令

```powershell
# 安装 / 同步依赖
python -m uv sync --python 3.12

# 运行单元测试
python -m uv run pytest

# 代码风格检查
python -m uv run ruff check src tests

# 启动 FastAPI 服务（开发热重载）
python -m uv run uvicorn repopilot.api.main:app --reload --port 8000
```
