"""掌柜智库：输出本地运行的常用命令。"""

if __name__ == "__main__":
    print("掌柜智库")
    print("启动 Web：uv run --locked uvicorn backend.app.main:app --host 127.0.0.1 --port 8000")
    print("离线检查：uv run --locked python -m unittest discover -s backend/tests -v")
    print("真实模型流程（会调用外部服务）：uv run --locked python -m scripts.smoke_pipeline")
