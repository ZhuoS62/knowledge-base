"""掌柜智库 FastAPI 入口。"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes import router
from backend.app.services.auth_utils import init_default_user


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时初始化用户存储；仅导入路由时不写入数据。
    init_default_user()
    yield


app = FastAPI(title="掌柜智库", description="RAG 智能知识库系统", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(router)
