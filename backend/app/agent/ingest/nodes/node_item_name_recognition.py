"""
节点4: 主体识别 - 用 LLM 识别文档描述的商品/产品名称
"""
from typing import List, Dict, Tuple
from langchain_core.messages import SystemMessage, HumanMessage
from backend.app.core.logger import logger
from backend.app.agent.ingest.node_base import NodeBase
from backend.app.agent.ingest.state import ImportGraphState
from backend.app.integrations.llm_utils import get_llm_client
from backend.app.agent.prompt_utils import load_prompt

DEFAULT_ITEM_NAME_CHUNK_K = 5
CONTEXT_TOTAL_MAX_CHARS = 2500


class NodeItemNameRecognition(NodeBase):
    name: str = "node_item_name_recognition"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        file_title = state.get("file_title", "")
        chunks = state.get("chunks", [])

        if not file_title:
            raise ValueError("缺失参数: file_title")
        if not chunks:
            raise ValueError("缺失参数: chunks")

        # 步骤1: 构建上下文
        context = self._build_context(chunks)

        # 步骤2: 调用 LLM 识别
        item_name = self._call_llm(file_title, context)

        # 步骤3: 回填到所有 Chunk
        state["item_name"] = item_name
        for chunk in chunks:
            chunk["item_name"] = item_name
        state["chunks"] = chunks

        logger.info(f"🏷️ 识别主体名称: {item_name}")
        return state

    def _build_context(self, chunks: List[Dict]) -> str:
        """构建 LLM 上下文（取前 K 个切片）"""
        parts = []
        total_chars = 0

        for idx, chunk in enumerate(chunks[:DEFAULT_ITEM_NAME_CHUNK_K], start=1):
            title = chunk.get("title", "").strip()
            content = chunk.get("content", "").strip()
            piece = f"【切片{idx}】标题: {title}\n内容: {content}"
            parts.append(piece)
            total_chars += len(piece)
            if total_chars > CONTEXT_TOTAL_MAX_CHARS:
                break

        return "\n\n".join(parts)[:CONTEXT_TOTAL_MAX_CHARS]

    def _call_llm(self, file_title: str, context: str) -> str:
        """调用 LLM 提取商品名"""
        if not context:
            return file_title

        try:
            prompt = f"""请根据以下文档片段，提取本文档描述的核心产品/商品名称。

文档标题: {file_title}
文档片段:
{context}

请直接返回产品名称（只返回名称本身，如"华为MateBook B5-420"），不要返回其他内容。
如果无法确定，请返回文档标题。"""

            llm = get_llm_client()
            response = llm.invoke(prompt)
            item_name = response.content.strip().replace("\n", "").replace(" ", "")

            if not item_name:
                return file_title

            logger.info(f"LLM 识别结果: {item_name}")
            return item_name

        except Exception as e:
            logger.error(f"LLM 识别失败: {e}")
            return file_title
