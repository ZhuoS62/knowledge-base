"""注册、登录与退出。"""
from fastapi import APIRouter
from pydantic import BaseModel

from backend.app.services.auth_utils import register, login, logout

router = APIRouter()


class AuthRequest(BaseModel):
    username: str
    password: str


@router.post("/api/register")
async def api_register(req: AuthRequest):
    return register(req.username, req.password)


@router.post("/api/login")
async def api_login(req: AuthRequest):
    return login(req.username, req.password)


@router.get("/api/logout")
async def api_logout(token: str = ""):
    logout(token)
    return {"ok": True}
