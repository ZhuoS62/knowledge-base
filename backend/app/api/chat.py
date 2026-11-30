"""问答任务、取消与 SSE 流。"""
import asyncio
import json
import uuid

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from backend.app.agent.query.main_graph import KBQueryWorkflow
from backend.app.agent.query.state import create_default_state as query_create_state
from backend.app.core.logger import logger

router = APIRouter()


class QueryRequest(BaseModel):
    query: str
    session_id: str = None
    username: str = "default"

sse_queues = {}
sse_tasks = {}
sse_usernames = {}


@router.post("/query")
async def query(req: QueryRequest):
    """提交查询"""
    session_id = req.session_id or str(uuid.uuid4())[:8]
    # 取消当前会话的旧任务
    if session_id in sse_tasks:
        sse_tasks[session_id].cancel()

    sse_queues[session_id] = asyncio.Queue()
    sse_usernames[session_id] = req.username

    async def process():
        try:
            state = query_create_state(
                session_id=session_id,
                username=req.username,
                original_query=req.query,
                is_stream=False,
            )

            # 跑检索流程（不生成答案）
            workflow = KBQueryWorkflow()
            final_state = workflow.run(state)

            # 获取答案和prompt
            answer = final_state.get("answer", "")
            prompt = final_state.get("prompt", "")

            # 如果是产品确认的反问/拒答（有answer但无prompt），直接输出
            if answer and not prompt:
                await sse_queues[session_id].put({
                    "event": "progress",
                    "data": json.dumps({"done_list": ["产品确认"], "running_list": []}),
                })
                for i in range(0, len(answer), 5):
                    await sse_queues[session_id].put({"event": "delta", "data": answer[i:i+5]})
                    await asyncio.sleep(0.015)
                await sse_queues[session_id].put({
                    "event": "final",
                    "data": json.dumps({"answer": answer, "status": "completed"}, ensure_ascii=False),
                })
                await sse_queues[session_id].put(None)
                sse_tasks.pop(session_id, None)
                return

            # 正常流程：展示所有节点完成进度
            all_nodes = ["产品确认", "向量检索", "HyDE检索", "网络搜索", "RRF融合", "Rerank重排", "答案生成"]
            await sse_queues[session_id].put({
                "event": "progress",
                "data": json.dumps({"done_list": all_nodes, "running_list": []}),
            })

            # 如果 answer_output 已生成答案，直接用
            if answer:
                for i in range(0, len(answer), 5):
                    await sse_queues[session_id].put({"event": "delta", "data": answer[i:i+5]})
                    await asyncio.sleep(0.015)
                await sse_queues[session_id].put({
                    "event": "final",
                    "data": json.dumps({"answer": answer, "status": "completed"}, ensure_ascii=False),
                })
                from backend.app.services.history_utils import save_chat_message
                save_chat_message(session_id, "assistant", answer,
                                  username=sse_usernames.get(session_id, "default"),
                                  item_names=final_state.get("item_names", []))
                await sse_queues[session_id].put(None)
                sse_tasks.pop(session_id, None)
                return

            # 没有现成答案 → 用 prompt 流式生成
            if not prompt:
                from backend.app.agent.prompt_utils import load_prompt
                docs = final_state.get("reranked_docs") or []
                docs_str = "\n\n".join(d.get("content", "")[:500] for d in docs[:5])
                history = final_state.get("history") or []
                hist_str = "\n".join(f"{m['role']}: {m['text'][:100]}" for m in history[-3:])
                item_names_str = ", ".join(final_state.get("item_names", [])) or "未知"
                question = final_state.get("rewritten_query") or final_state.get("original_query", "")
                prompt = load_prompt("answer_out", context=docs_str or "无", history=hist_str or "无",
                                     item_names=item_names_str, question=question)

            # LLM 流式
            from backend.app.integrations.llm_utils import get_llm_client
            llm = get_llm_client()
            full_text = ""
            for chunk in llm.stream(prompt):
                delta = getattr(chunk, "content", "") or ""
                if delta:
                    full_text += delta
                    await sse_queues[session_id].put({"event": "delta", "data": delta})
                    await asyncio.sleep(0.01)

            # 保存到历史
            from backend.app.services.history_utils import save_chat_message
            uname = sse_usernames.get(session_id, "default")
            save_chat_message(session_id, "assistant", full_text,
                              username=uname,
                              item_names=final_state.get("item_names", []))

            await sse_queues[session_id].put({
                "event": "final",
                "data": json.dumps({"answer": full_text, "status": "completed"}, ensure_ascii=False),
            })

        except asyncio.CancelledError:
            logger.info(f"查询被取消: {session_id}")
            await sse_queues[session_id].put({"event": "error", "data": "查询已被用户终止"})
        except Exception as e:
            logger.exception("查询流程异常")
            await sse_queues[session_id].put({"event": "error", "data": f"查询失败: {str(e)[:200]}"})

        await sse_queues[session_id].put(None)
        sse_tasks.pop(session_id, None)

    task = asyncio.create_task(process())
    sse_tasks[session_id] = task
    return {"message": "查询已提交", "session_id": session_id}


@router.post("/cancel/{session_id}")
async def cancel_query(session_id: str):
    """终止正在执行的查询"""
    task = sse_tasks.get(session_id)
    if task and not task.done():
        task.cancel()
        return {"message": "已终止", "session_id": session_id}
    return {"message": "没有正在执行的查询", "session_id": session_id}


@router.get("/stream/{session_id}")
async def stream(session_id: str):
    async def generator():
        for _ in range(30):
            if session_id in sse_queues:
                break
            await asyncio.sleep(0.1)

        if session_id not in sse_queues:
            yield f"event: error\ndata: 会话不存在\n\n"
            return

        queue = sse_queues[session_id]
        while True:
            msg = await queue.get()
            if msg is None:
                break
            data = msg['data']
            yield f"event: {msg['event']}\ndata: {data}\n\n"

        sse_queues.pop(session_id, None)

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )
