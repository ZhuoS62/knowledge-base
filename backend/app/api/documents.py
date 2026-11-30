"""文档导入与索引状态。"""
import uuid

from fastapi import APIRouter, File, UploadFile

from backend.app.agent.ingest.main_graph import KBImportWorkflow
from backend.app.agent.ingest.state import create_default_state as import_create_state
from backend.app.core.logger import logger
from backend.app.core.paths import OUTPUT_DIR

router = APIRouter()


@router.post("/upload")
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

@router.get("/status")
async def status():
    """查看知识库状态"""
    from backend.app.integrations.faiss_utils import get_faiss_store
    store = get_faiss_store("kb_chunks")
    has_data = store.has_collection() and store.index and store.index.ntotal > 0
    return {
        "has_data": has_data,
        "total_chunks": store.index.ntotal if (store.index and has_data) else 0,
        "products": list(set(m.get("item_name", "") for m in store.metadata))[:10] if has_data else [],
    }
