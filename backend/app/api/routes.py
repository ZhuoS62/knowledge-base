"""组装各功能的 HTTP / SSE 路由。"""
from fastapi import APIRouter

from backend.app.api import auth, chat, documents, history, pages

router = APIRouter()
for feature in (auth, pages, documents, chat, history):
    router.include_router(feature.router)


@router.get("/health")
async def health():
    return {"ok": True}
