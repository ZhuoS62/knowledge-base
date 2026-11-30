"""
节点5: 向量化 - 将文本切片转化为向量（稠密+稀疏）
"""
from typing import List, Dict
from backend.app.core.logger import logger
from backend.app.agent.ingest.node_base import NodeBase
from backend.app.agent.ingest.state import ImportGraphState
from backend.app.integrations.embedding_utils import generate_embeddings


class NodeBgeEmbedding(NodeBase):
    name: str = "node_bge_embedding"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        chunks = state.get("chunks", [])

        if not chunks:
            raise ValueError("缺失参数: chunks")

        item_name = state.get("item_name", "")
        batch_size = 5
        output_data = []

        total = len(chunks)
        for i in range(0, total, batch_size):
            batch = chunks[i:i + batch_size]
            start_idx, end_idx = i + 1, min(i + len(batch), total)

            # 拼接文本：商品名 + 内容
            input_texts = []
            for doc in batch:
                text = f"{doc.get('item_name', item_name)}\n{doc.get('content', '')}"
                input_texts.append(text)

            # 生成向量
            embeddings = generate_embeddings(input_texts)
            if not embeddings or not embeddings.get("dense"):
                raise RuntimeError(f"向量生成失败: 第{start_idx}-{end_idx}条")

            for j, doc in enumerate(batch):
                item = doc.copy()
                item["dense_vector"] = embeddings["dense"][j]
                item["sparse_vector"] = embeddings["sparse"][j]
                output_data.append(item)

            logger.info(f"✅ 向量化: {start_idx}-{end_idx}/{total}")

        state["chunks"] = output_data
        logger.info(f"🎯 向量化完成: {len(output_data)} 条")
        return state
