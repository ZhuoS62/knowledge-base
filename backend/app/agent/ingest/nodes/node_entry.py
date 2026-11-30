"""
节点1: 入口节点 - 判断文件类型并决定后续路由
"""
import os
from os.path import splitext
from backend.app.core.logger import logger
from backend.app.agent.ingest.node_base import NodeBase
from backend.app.agent.ingest.state import ImportGraphState


class NodeEntry(NodeBase):
    name: str = "node_entry"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        file_path = state.get("import_file_path", "").strip()
        file_dir = state.get("file_dir", "").strip()

        if not file_path:
            raise ValueError("缺失参数: import_file_path")
        if not file_dir:
            raise ValueError("缺失参数: file_dir")

        # 提取文件名（不含后缀）
        file_name = os.path.basename(file_path)
        state["file_title"] = splitext(file_name)[0]

        # 判断文件类型
        if file_path.endswith(".pdf"):
            state["is_pdf_read_enabled"] = True
            state["pdf_path"] = file_path
            logger.info(f"📄 识别为 PDF 文件: {file_name}")
        elif file_path.endswith(".md"):
            state["is_md_read_enabled"] = True
            state["md_path"] = file_path
            logger.info(f"📝 识别为 Markdown 文件: {file_name}")
        else:
            logger.warning(f"⚠️ 不支持的文件格式: {file_name}")

        return state
