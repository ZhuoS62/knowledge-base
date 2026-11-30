"""
对话历史管理工具 - 按用户隔离存储（内存字典）
"""
from typing import List, Dict, Optional
import time
from backend.app.core.logger import logger

# 按用户隔离: {username: {session_id: [messages]}}
_history_store: Dict[str, Dict[str, List[Dict]]] = {}


def save_chat_message(
    session_id: str,
    role: str,
    text: str,
    username: str = "default",
    rewritten_query: str = "",
    item_names: List[str] = None,
    image_urls: List[str] = None,
    message_id: str = None,
) -> str:
    """保存一条对话消息"""
    if username not in _history_store:
        _history_store[username] = {}
    if session_id not in _history_store[username]:
        _history_store[username][session_id] = []

    msg = {
        "_id": message_id or f"msg_{int(time.time() * 1000)}",
        "session_id": session_id,
        "role": role,
        "text": text,
        "rewritten_query": rewritten_query,
        "item_names": item_names or [],
        "image_urls": image_urls or [],
        "ts": int(time.time()),
    }

    if message_id:
        for i, m in enumerate(_history_store[username][session_id]):
            if m.get("_id") == message_id:
                _history_store[username][session_id][i] = msg
                return message_id

    _history_store[username][session_id].append(msg)
    logger.debug(f"保存消息: user={username}, session={session_id}, role={role}")
    return msg["_id"]


def get_recent_messages(session_id: str, username: str = "default", limit: int = 10) -> List[Dict]:
    """获取最近的 N 条对话消息"""
    user_sessions = _history_store.get(username, {})
    messages = user_sessions.get(session_id, [])
    return messages[-limit:]


def update_message_item_names(message_ids: List[str], item_names: List[str], username: str = "default"):
    """批量更新消息的商品名关联"""
    for session_msgs in _history_store.get(username, {}).values():
        for msg in session_msgs:
            if msg.get("_id") in message_ids:
                msg["item_names"] = item_names


def clear_history(session_id: str, username: str = "default") -> int:
    """清空会话历史"""
    user_sessions = _history_store.get(username, {})
    count = len(user_sessions.get(session_id, []))
    if session_id in user_sessions:
        del user_sessions[session_id]
    return count


def get_user_sessions(username: str) -> list:
    """获取某用户的所有会话列表"""
    user_sessions = _history_store.get(username, {})
    sessions = []
    for sid, msgs in user_sessions.items():
        first_q = ""
        for m in msgs:
            if m.get("role") == "user":
                first_q = m.get("text", "")[:30]
                break
        sessions.append({
            "session_id": sid,
            "message_count": len(msgs),
            "first_question": first_q,
            "last_ts": msgs[-1].get("ts", 0) if msgs else 0,
        })
    sessions.sort(key=lambda x: x["last_ts"], reverse=True)
    return sessions
