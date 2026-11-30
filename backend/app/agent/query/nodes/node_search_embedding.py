"""
节点2: 向量检索 - 对改写后的问题进行混合检索
"""
from backend.app.core.logger import logger
from backend.app.agent.query.node_base import NodeBase
from backend.app.agent.query.state import QueryGraphState
from backend.app.integrations.embedding_utils import generate_embeddings
from backend.app.integrations.faiss_utils import get_faiss_store


class NodeSearchEmbedding(NodeBase):
    name: str = "node_search_embedding"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        query = state.get("rewritten_query") or state.get("original_query", "")

        logger.info(f"🔍 向量检索: {query[:50]}...")

        try:
            # 生成向量
            embeddings = generate_embeddings([query])
            dense_vec = embeddings["dense"][0]

            # 在 FAISS 中搜索
            store = get_faiss_store("kb_chunks")
            results = store.search(dense_vec, limit=5)

            logger.info(f"✅ 向量检索完成: 召回 {len(results)} 条")
            return {"embedding_chunks": results}

        except Exception as e:
            logger.exception(f"向量检索失败: {e}")
            return {"embedding_chunks": []}
