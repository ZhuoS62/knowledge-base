"""同源提供登录 HTML 与聊天 HTML。"""
from fastapi import APIRouter
from fastapi.responses import FileResponse

from backend.app.core.paths import FRONTEND_FEATURES_DIR

router = APIRouter()


@router.get("/login.html")
async def login_page():
    html_path = FRONTEND_FEATURES_DIR / "auth" / "login.html"
    if not html_path.exists():
        return {"message": "页面不存在"}
    return FileResponse(html_path, media_type="text/html")


@router.get("/")
async def index():
    html_path = FRONTEND_FEATURES_DIR / "chat" / "index.html"
    if not html_path.exists():
        return {"message": "页面不存在"}
    return FileResponse(html_path, media_type="text/html")
