"""会话列表和历史消息。"""
from fastapi import APIRouter

router = APIRouter()


@router.get("/sessions")
async def list_sessions(username: str = "default"):
    """获取指定用户的会话列表"""
    from backend.app.services.history_utils import get_user_sessions
    return {"sessions": get_user_sessions(username)}


@router.get("/history/{session_id}")
async def get_history(session_id: str, username: str = "default"):
    """获取指定会话的历史消息"""
    from backend.app.services.history_utils import get_recent_messages
    messages = get_recent_messages(session_id, username=username, limit=50)
    items = []
    for m in messages:
        items.append({
            "role": m.get("role", ""),
            "text": m.get("text", ""),
            "ts": m.get("ts", 0),
        })
    return {"session_id": session_id, "items": items}
