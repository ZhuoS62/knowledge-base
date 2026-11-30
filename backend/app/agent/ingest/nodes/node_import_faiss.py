"""
节点6: 存入 FAISS - 将向量数据存入 FAISS 向量库
（原项目使用 Milvus，此处用 FAISS 简化替代）
"""
from typing import List, Dict
from backend.app.core.logger import logger
from backend.app.agent.ingest.node_base import NodeBase
from backend.app.agent.ingest.state import ImportGraphState
from backend.app.integrations.faiss_utils import get_faiss_store


class NodeImportFaiss(NodeBase):
    name: str = "node_import_faiss"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        chunks = state.get("chunks", [])
        if not chunks:
            raise ValueError("缺失参数: chunks")

        # 校验向量字段
        if "dense_vector" not in chunks[0]:
            raise ValueError("Chunk 中缺失 dense_vector 字段")

        item_name = state.get("item_name", "未知产品")
        collection_name = "kb_chunks"

        # 获取 FAISS 集合
        store = get_faiss_store(collection_name)

        # 准备向量和元数据
        vectors = [c["dense_vector"] for c in chunks]
        metadata_list = []
        for c in chunks:
            meta = {
                "content": c.get("content", ""),
                "title": c.get("title", ""),
                "parent_title": c.get("parent_title", ""),
                "part": c.get("part", 0),
                "file_title": c.get("file_title", ""),
                "item_name": c.get("item_name", ""),
            }
            metadata_list.append(meta)

        # 插入 FAISS
        store.insert(vectors, metadata_list)

        logger.info(f"💾 存入 FAISS: {len(vectors)} 条向量 → 集合 '{collection_name}'")
        return state
