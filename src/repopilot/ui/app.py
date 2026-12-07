"""RepoPilot Streamlit 交互式演示前端（里程碑 M4）。

四大功能页签直接对应项目核心简历亮点：
1. 💬 流式代码问答：对接 `POST /chat/stream`，实时渲染工具调用轨迹、首字延迟（TTFT）与流式文本；
2. 🔍 混合 RAG 对比：同屏并排对比 `bm25` / `vector` / `hybrid (RRF)` 的 Top-K 命中与排名；
3. 🤖 多 Agent & 人工审批：可视化 Planner 计划、代码 Unified Diff 以及【批准/拒绝】HITL 按钮；
4. 📊 可观测性监控：展示服务总请求数、平均耗时、P95 延迟与最近调用明细。
"""

import json
import os
import time
from collections.abc import Iterator
from typing import Any
from uuid import uuid4

import httpx
import streamlit as st
from dotenv import load_dotenv

# 优先加载 .env，确保 NO_PROXY=localhost,127.0.0.1 生效，避免本地请求被系统代理拦截
load_dotenv()


def iter_sse_events(response: httpx.Response) -> Iterator[tuple[str, dict[str, Any]]]:
    """逐行解析 FastAPI 返回的 SSE 事件流，产出 `(event_name, json_payload)`。"""
    event_name = ""
    for raw_line in response.iter_lines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("event:"):
            event_name = line.removeprefix("event:").strip()
        elif line.startswith("data:") and event_name:
            data_str = line.removeprefix("data:").strip()
            try:
                payload = json.loads(data_str)
            except json.JSONDecodeError:
                payload = {"raw": data_str}
            yield event_name, payload
            event_name = ""


def _render_sidebar() -> tuple[str, str]:
    """渲染左侧配置栏：后端地址、健康检查、仓库路径、一键建索引与会话管理。"""
    with st.sidebar:
        st.title("🧭 RepoPilot")
        st.caption("代码库与技术文档智能研发 Agent")

        default_api = os.getenv("API_BASE_URL", "http://localhost:8000")
        api_base = st.text_input("FastAPI 后端地址", value=default_api).rstrip("/")

        default_repo = os.getenv("TARGET_REPO_PATH", "")
        repo_path = st.text_input("目标代码仓库路径", value=default_repo)

        # 实时健康检查
        try:
            health = httpx.get(f"{api_base}/health", timeout=3.0).json()
            st.success(f"后端在线 · 模型: `{health.get('model', '-')}`")
        except Exception as exc:
            st.error(f"无法连接后端：{exc}")

        st.divider()

        # 一键构建 / 刷新混合 RAG 索引
        if st.button("🔄 构建 / 刷新混合 RAG 索引", use_container_width=True):
            with st.spinner("正在执行 AST 分块与 Gemini 向量化..."):
                try:
                    resp = httpx.post(
                        f"{api_base}/index",
                        json={"repo_path": repo_path or None, "force_rebuild": True},
                        timeout=120.0,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    st.success(
                        f"索引完成：共 {data['chunk_count']} 个代码块，"
                        f"耗时 {data['elapsed_ms']} ms"
                    )
                except Exception as exc:
                    st.error(f"建索引失败：{exc}")

        st.divider()
        if "chat_thread_id" not in st.session_state:
            st.session_state.chat_thread_id = f"ui-{uuid4().hex[:8]}"
        if "chat_messages" not in st.session_state:
            st.session_state.chat_messages = []

        st.text(f"当前会话 ID: {st.session_state.chat_thread_id}")
        if st.button("🆕 新建对话会话", use_container_width=True):
            st.session_state.chat_thread_id = f"ui-{uuid4().hex[:8]}"
            st.session_state.chat_messages = []
            st.rerun()

    return api_base, repo_path


def _render_chat_tab(api_base: str, repo_path: str) -> None:
    """Tab 1：对接 POST /chat/stream 的流式问答与工具调用轨迹展示。"""
    st.subheader("💬 流式代码库问答（LangGraph ReAct + 混合 RAG）")

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            if msg.get("tools"):
                with st.expander(f"🔧 本轮调用了 {len(msg['tools'])} 次工具", expanded=False):
                    for item in msg["tools"]:
                        st.markdown(f"- **`{item['name']}`** `{item.get('args', {})}`")
                        if item.get("preview"):
                            st.code(item["preview"], language="text")
            st.markdown(msg["content"])
            if msg.get("timing"):
                st.caption(msg["timing"])

    prompt = st.chat_input("输入关于代码库的问题，例如：路径穿越是怎么防御的？")
    if not prompt:
        return

    st.session_state.chat_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        tool_box = st.status("正在思考并检索源码...", expanded=True)
        answer_placeholder = st.empty()
        full_answer = ""
        tool_records: list[dict[str, Any]] = []
        t_start = time.perf_counter()
        ttft_ms: float | None = None

        try:
            with httpx.stream(
                "POST",
                f"{api_base}/chat/stream",
                json={
                    "message": prompt,
                    "thread_id": st.session_state.chat_thread_id,
                    "repo_path": repo_path or None,
                },
                timeout=120.0,
            ) as response:
                response.raise_for_status()
                for event, data in iter_sse_events(response):
                    if event == "tool_call":
                        tool_records.append({"name": data["name"], "args": data.get("args", {})})
                        tool_box.write(f"➡️ 调用工具 **`{data['name']}`**: `{data.get('args')}`")
                    elif event == "tool_result":
                        if tool_records:
                            tool_records[-1]["preview"] = data.get("preview", "")
                        tool_box.write(f"✅ **`{data['name']}`** 返回结果")
                    elif event == "token":
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - t_start) * 1000, 1)
                        full_answer += data.get("content", "")
                        answer_placeholder.markdown(full_answer + "▌")
                    elif event == "error":
                        st.error(f"服务端报错：{data.get('detail')}")

            total_ms = round((time.perf_counter() - t_start) * 1000, 1)
            tool_box.update(
                label=f"完成推理（共调用 {len(tool_records)} 次工具）",
                state="complete",
                expanded=False,
            )
            answer_placeholder.markdown(full_answer or "(无文本返回)")
            timing_note = (
                f"⏱️ 首字延迟 TTFT: {ttft_ms or total_ms} ms | 总耗时: {total_ms} ms"
            )
            st.caption(timing_note)

            st.session_state.chat_messages.append(
                {
                    "role": "assistant",
                    "content": full_answer,
                    "tools": tool_records,
                    "timing": timing_note,
                }
            )
        except Exception as exc:
            tool_box.update(label="请求失败", state="error")
            st.error(f"流式请求异常：{exc}")


def _render_rag_tab(api_base: str, repo_path: str) -> None:
    """Tab 2：三列同屏对比 BM25 / 向量 / 混合 RRF 检索效果。"""
    st.subheader("🔍 混合 RAG 召回对比调试（BM25 vs 向量 vs RRF 融合）")
    col_q, col_k = st.columns([4, 1])
    query = col_q.text_input(
        "检索测试问题",
        value="服务重启后会话历史是怎么恢复的？",
    )
    top_k = col_k.number_input("Top-K", min_value=1, max_value=10, value=3)

    if not st.button("🚀 同屏对比三种检索模式"):
        return

    modes = [
        ("bm25", "纯 BM25（词法）"),
        ("vector", "纯向量（语义）"),
        ("hybrid", "混合 RRF（推荐）"),
    ]
    cols = st.columns(3)
    for col, (mode_key, label) in zip(cols, modes, strict=True):
        with col:
            st.markdown(f"#### {label}")
            try:
                resp = httpx.post(
                    f"{api_base}/retrieve",
                    json={
                        "query": query,
                        "repo_path": repo_path or None,
                        "top_k": int(top_k),
                        "mode": mode_key,
                    },
                    timeout=30.0,
                )
                resp.raise_for_status()
                results = resp.json().get("results", [])
                if not results:
                    st.info("无命中结果")
                for rank, item in enumerate(results, start=1):
                    chunk = item["chunk"]
                    loc = f"{chunk['file_path']}:{chunk['start_line']}-{chunk['end_line']}"
                    st.markdown(
                        f"**#{rank} `{loc}`**\n"
                        f"- 符号：`{chunk['symbol_name']}`\n"
                        f"- 分数：`{item['score']:.4f}` "
                        f"(BM25: #{item['bm25_rank']} / Vec: #{item['vector_rank']})"
                    )
                    with st.expander("查看代码切片"):
                        st.code(chunk["content"][:500], language="python")
            except Exception as exc:
                st.error(f"检索失败：{exc}")


def _render_workflow_tab(api_base: str, repo_path: str) -> None:
    """Tab 3：多智能体协作（Planner/Researcher/Coder/Reviewer）与 HITL 人工审批面板。"""
    st.subheader("🤖 多智能体协同 & 人工审批改代码（HITL `interrupt()`）")
    st.caption(
        "提交改代码需求后，Coder 生成补丁并由 Reviewer 自动做 AST 语法校验，"
        "随后在写磁盘前**挂起等待你批准或拒绝**。"
    )

    task_input = st.text_area(
        "研发任务描述",
        value="请分析这个仓库里 SQLite 持久化是怎么实现的，列出关键文件。",
        height=90,
    )

    if st.button("▶️ 启动多 Agent 工作流", type="primary"):
        wf_thread = f"wf-{uuid4().hex[:8]}"
        with st.spinner("Planner → Researcher → Coder/Reviewer 协同执行中..."):
            try:
                resp = httpx.post(
                    f"{api_base}/workflow/run",
                    json={
                        "task": task_input,
                        "thread_id": wf_thread,
                        "repo_path": repo_path or None,
                    },
                    timeout=120.0,
                )
                resp.raise_for_status()
                st.session_state.workflow_state = resp.json()
            except Exception as exc:
                st.error(f"工作流执行失败：{exc}")

    wf = st.session_state.get("workflow_state")
    if not wf:
        return

    st.divider()
    st.markdown(
        f"**Thread ID**: `{wf['thread_id']}` · **意图路由**: `{wf.get('intent')}` · "
        f"**状态**: `{wf['status']}`"
    )
    if wf.get("plan"):
        st.markdown("**📋 Planner 拆解步骤：**")
        for idx, step in enumerate(wf["plan"], start=1):
            st.markdown(f"{idx}. {step}")

    if wf["status"] == "waiting_approval" and wf.get("pending_approval"):
        pa = wf["pending_approval"]
        st.warning(
            f"⏸️ 工作流已挂起，等待你审批对 **`{pa['file_path']}`** 的修改（当前磁盘 0 改动）"
        )
        st.markdown(f"**改动摘要**：{pa['summary']}")
        if pa.get("review_feedback"):
            st.info(f"🧐 Reviewer 自动审查意见：{pa['review_feedback']}")
        st.code(pa["unified_diff"] or "(空 Diff)", language="diff")

        comment = st.text_input("审批备注（可选）", key="hitl_comment")
        c1, c2 = st.columns(2)
        if c1.button("✅ 批准并写入文件", type="primary", use_container_width=True):
            _resume_workflow(api_base, wf["thread_id"], approved=True, comment=comment)
        if c2.button("❌ 拒绝修改（保持原样）", use_container_width=True):
            _resume_workflow(api_base, wf["thread_id"], approved=False, comment=comment)
    else:
        st.success("✅ 工作流执行完毕")
        st.markdown(wf.get("final_answer", ""))


def _resume_workflow(api_base: str, thread_id: str, *, approved: bool, comment: str) -> None:
    with st.spinner("正在从 SQLite 断点恢复工作流..."):
        try:
            resp = httpx.post(
                f"{api_base}/workflow/resume",
                json={"thread_id": thread_id, "approved": approved, "comment": comment},
                timeout=60.0,
            )
            resp.raise_for_status()
            st.session_state.workflow_state = resp.json()
            st.rerun()
        except Exception as exc:
            st.error(f"审批恢复失败：{exc}")


def _render_metrics_tab(api_base: str) -> None:
    """Tab 4：对接 GET /metrics 展示接口延迟（平均/P95）与最近调用轨迹。"""
    st.subheader("📊 服务可观测性与延迟监控")
    if st.button("🔄 刷新指标"):
        st.rerun()

    try:
        data = httpx.get(f"{api_base}/metrics", timeout=5.0).json()
    except Exception as exc:
        st.error(f"获取监控指标失败：{exc}")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("累计请求数", data["total_requests"])
    c2.metric("平均耗时 (ms)", data["avg_latency_ms"])
    c3.metric("P95 延迟 (ms)", data["p95_latency_ms"])

    if data["by_path"]:
        st.markdown("#### 各接口性能统计")
        st.dataframe(data["by_path"], use_container_width=True, hide_index=True)

    if data["recent"]:
        st.markdown("#### 最近 20 条请求轨迹")
        st.dataframe(data["recent"], use_container_width=True, hide_index=True)
    else:
        st.info("暂无接口请求记录，去前面几个页签发一次请求后再点刷新即可看到统计。")


def main() -> None:
    st.set_page_config(page_title="RepoPilot 智能研发 Agent", page_icon="🧭", layout="wide")
    api_base, repo_path = _render_sidebar()

    tab_chat, tab_rag, tab_wf, tab_metrics = st.tabs(
        ["💬 流式代码问答", "🔍 混合 RAG 对比", "🤖 多 Agent & 人工审批", "📊 可观测性监控"]
    )
    with tab_chat:
        _render_chat_tab(api_base, repo_path)
    with tab_rag:
        _render_rag_tab(api_base, repo_path)
    with tab_wf:
        _render_workflow_tab(api_base, repo_path)
    with tab_metrics:
        _render_metrics_tab(api_base)


if __name__ == "__main__":
    main()
