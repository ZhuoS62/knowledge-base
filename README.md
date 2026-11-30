# 掌柜智库 · RAG 知识库

把产品 PDF 手册整理成可搜索的知识库。导入后可以用自然语言提问，网页通过 SSE 显示检索进度和回答。仓库附有打印机手册作为演示资料。

## 它怎么工作

| 流程 | 步骤 |
| --- | --- |
| 导入 | PDF 转 Markdown → 文档切分 → 识别产品 → 生成向量 → 写入 FAISS |
| 问答 | 确认产品 → 向量检索、HyDE 检索及网页检索 → RRF 合并排序 → Rerank 重排 → 生成回答 |

后端用 Python 3.11、FastAPI 和 LangGraph；向量索引使用 FAISS，模型默认配置为 DashScope 的 OpenAI 兼容接口。前端使用原生 HTML、CSS 和 JavaScript，目前由 FastAPI 同源提供，不用装 Node.js 或启动单独的前端服务。

## 本地运行

在仓库根目录执行：

```bash
uv sync --locked
uv run --locked uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

- 网页：<http://127.0.0.1:8000/>；还没有账号可以在登录页注册本地测试账号。
- 健康检查：<http://127.0.0.1:8000/health>；接口文档：<http://127.0.0.1:8000/docs>。
- 只打开网页或检查健康状态不需要模型密钥。要导入 PDF 或实际问答，先把 `.env.example` 复制为根目录下的 `.env`，设置 `OPENAI_API_KEY`，再重启服务。不要提交密钥。
- 登录存储优先尝试 MongoDB（可选，配置项 `MONGO_URL`）；不可用时回退到本地 `data/users.json`。问答会话历史保存在当前进程，重启后不保留。

建议先上传一份允许用于演示的 PDF，等导入完成，再问一个能在手册里查到的问题。实际导入和问答可能向外部模型或搜索服务发送文档片段、图片或问题，也可能产生费用。**这是本地演示配置，不直接部署到公网或接入生产资料。**

## 项目结构

```text
knowledge-base/
├── backend/
│   ├── app/
│   │   ├── main.py           # FastAPI 装配和启动
│   │   ├── api/              # 按 auth / pages / documents / chat / history 拆路由
│   │   ├── agent/
│   │   │   ├── ingest/       # 文档导入：图、状态、节点
│   │   │   ├── query/        # 检索问答：图、状态、节点
│   │   │   └── prompts/      # 提示词模板
│   │   ├── services/         # 账号和对话历史
│   │   ├── integrations/     # 模型、Embedding、FAISS 接入
│   │   └── core/             # 配置、路径、日志
│   └── tests/                # 不调用真实模型的结构与接口回归
├── frontend/src/features/
│   ├── auth/                 # 登录、注册
│   └── chat/                 # 上传、问答、进度和会话列表
├── data/docs/                # 随仓演示手册
├── scripts/smoke_pipeline.py # 可选的真实导入和查询
├── pyproject.toml
└── uv.lock
```

运行时的 FAISS 索引默认在 `data/faiss_index/`，上传和处理产物在 `output/`；这两处不进入 Git。项目暂不需要额外的前端构建、Compose 或 Agent 评测框架。

## 开发验证

```bash
# 本地回归：不需要真实模型或 MongoDB
uv run --locked python -m unittest discover -s backend/tests -v

# 可选：用演示手册跑真实导入 + 查询，会调用外部服务并写入本地索引
uv run --locked python -m scripts.smoke_pipeline
```

从旧版迁移：启动模块由 `app.server:app` 改为 `backend.app.main:app`；原来的 `test_pipeline.py` 迁到 `scripts/smoke_pipeline.py`。浏览器页面地址及 API 路径不变。
