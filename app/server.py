"""
掌柜智库 - Web 服务（FastAPI + SSE 流式输出）
启动: uv run uvicorn app.server:app --host 0.0.0.0 --port 8000 --reload
"""
import uuid
import json
import asyncio
from pathlib import Path
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.core.logger import logger
from app.import_process.main_graph import KBImportWorkflow
from app.import_process.state import create_default_state as import_create_state
from app.query_process.main_graph import KBQueryWorkflow
from app.query_process.state import create_default_state as query_create_state
from app.core.paths import OUTPUT_DIR, PROJECT_ROOT
from app.utils.auth_utils import register, login, check_token, logout, init_default_user

app = FastAPI(title="掌柜智库", description="RAG 智能知识库系统")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

init_default_user()

# ==================== 认证接口 ====================

class AuthRequest(BaseModel):
    username: str
    password: str


@app.post("/api/register")
async def api_register(req: AuthRequest):
    return register(req.username, req.password)


@app.post("/api/login")
async def api_login(req: AuthRequest):
    return login(req.username, req.password)


@app.get("/api/logout")
async def api_logout(token: str = ""):
    logout(token)
    return {"ok": True}


@app.get("/login.html")
async def login_page():
    html_path = PROJECT_ROOT / "app" / "login.html"
    if not html_path.exists():
        return {"message": "页面不存在"}
    return FileResponse(html_path, media_type="text/html")


# ==================== 前端页面（需登录） ====================

@app.get("/")
async def index():
    html_path = PROJECT_ROOT / "app" / "chat.html"
    if not html_path.exists():
        return {"message": "页面不存在"}
    return FileResponse(html_path, media_type="text/html")


# ==================== 导入（同步，等完成再返回） ====================

@app.post("/upload")
async def upload(files: list[UploadFile] = File(...)):
    """上传文件并同步执行导入，直接返回结果"""
    results = []
    for file in files:
        task_id = str(uuid.uuid4())[:8]
        file_dir = OUTPUT_DIR / task_id
        file_dir.mkdir(parents=True, exist_ok=True)

        file_path = file_dir / file.filename
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)

        try:
            state = import_create_state(
                task_id=task_id,
                import_file_path=str(file_path),
                file_dir=str(file_dir),
            )
            KBImportWorkflow().run(state)

            chunk_count = len(state.get("chunks", []))
            item_name = state.get("item_name", "未知")
            results.append({
                "task_id": task_id,
                "filename": file.filename,
                "status": "ok",
                "chunks": chunk_count,
                "product": item_name,
            })
            logger.info(f"✅ 导入成功: {file.filename}, {chunk_count} chunks, 产品={item_name}")

        except Exception as e:
            logger.exception(f"❌ 导入失败: {file.filename}")
            results.append({
                "task_id": task_id,
                "filename": file.filename,
                "status": "error",
                "error": str(e)[:300],
            })

    return {"code": 0, "results": results}


# ==================== 状态查询 ====================

@app.get("/status")
async def status():
    """查看知识库状态"""
    from app.utils.faiss_utils import get_faiss_store
    store = get_faiss_store("kb_chunks")
    has_data = store.has_collection() and store.index and store.index.ntotal > 0
    return {
        "has_data": has_data,
        "total_chunks": store.index.ntotal if (store.index and has_data) else 0,
        "products": list(set(m.get("item_name", "") for m in store.metadata))[:10] if has_data else [],
    }


# ==================== 查询 + SSE ====================

class QueryRequest(BaseModel):
    query: str
    session_id: str = None
    username: str = "default"

sse_queues = {}
sse_tasks = {}
sse_usernames = {}


@app.post("/query")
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
                from app.utils.history_utils import save_chat_message
                save_chat_message(session_id, "assistant", answer,
                                  username=sse_usernames.get(session_id, "default"),
                                  item_names=final_state.get("item_names", []))
                await sse_queues[session_id].put(None)
                sse_tasks.pop(session_id, None)
                return

            # 没有现成答案 → 用 prompt 流式生成
            if not prompt:
                from app.utils.prompt_utils import load_prompt
                docs = final_state.get("reranked_docs") or []
                docs_str = "\n\n".join(d.get("content", "")[:500] for d in docs[:5])
                history = final_state.get("history") or []
                hist_str = "\n".join(f"{m['role']}: {m['text'][:100]}" for m in history[-3:])
                item_names_str = ", ".join(final_state.get("item_names", [])) or "未知"
                question = final_state.get("rewritten_query") or final_state.get("original_query", "")
                prompt = load_prompt("answer_out", context=docs_str or "无", history=hist_str or "无",
                                     item_names=item_names_str, question=question)

            # LLM 流式
            from app.utils.llm_utils import get_llm_client
            llm = get_llm_client()
            full_text = ""
            for chunk in llm.stream(prompt):
                delta = getattr(chunk, "content", "") or ""
                if delta:
                    full_text += delta
                    await sse_queues[session_id].put({"event": "delta", "data": delta})
                    await asyncio.sleep(0.01)

            # 保存到历史
            from app.utils.history_utils import save_chat_message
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


@app.post("/cancel/{session_id}")
async def cancel_query(session_id: str):
    """终止正在执行的查询"""
    task = sse_tasks.get(session_id)
    if task and not task.done():
        task.cancel()
        return {"message": "已终止", "session_id": session_id}
    return {"message": "没有正在执行的查询", "session_id": session_id}


@app.get("/stream/{session_id}")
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


# ==================== 历史记录 ====================

@app.get("/sessions")
async def list_sessions(username: str = "default"):
    """获取指定用户的会话列表"""
    from app.utils.history_utils import get_user_sessions
    return {"sessions": get_user_sessions(username)}


@app.get("/history/{session_id}")
async def get_history(session_id: str, username: str = "default"):
    """获取指定会话的历史消息"""
    from app.utils.history_utils import get_recent_messages
    messages = get_recent_messages(session_id, username=username, limit=50)
    items = []
    for m in messages:
        items.append({
            "role": m.get("role", ""),
            "text": m.get("text", ""),
            "ts": m.get("ts", 0),
        })
    return {"session_id": session_id, "items": items}


@app.get("/health")
async def health():
    return {"ok": True}
