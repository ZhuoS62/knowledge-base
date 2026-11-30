"""
节点3: HyDE 假设性文档向量检索
"""
from backend.app.core.logger import logger
from backend.app.agent.query.node_base import NodeBase
from backend.app.agent.query.state import QueryGraphState
from backend.app.integrations.llm_utils import get_llm_client
from backend.app.agent.prompt_utils import load_prompt
from backend.app.integrations.embedding_utils import generate_embeddings
from backend.app.integrations.faiss_utils import get_faiss_store


class NodeSearchEmbeddingHyde(NodeBase):
    name: str = "node_search_embedding_hyde"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        rewritten_query = state.get("rewritten_query") or state.get("original_query", "")

        try:
            # 步骤1: 用 LLM 生成假设性答案
            logger.info("🧠 生成 HyDE 假设文档...")
            llm = get_llm_client()
            hyde_prompt = load_prompt("hyde_prompt", rewritten_query=rewritten_query)
            response = llm.invoke(hyde_prompt)
            hyde_doc = response.content

            # 步骤2: 拼接原始问题 + 假设文档，生成向量
            combined = f"{rewritten_query} {hyde_doc}"
            embeddings = generate_embeddings([combined])
            dense_vec = embeddings["dense"][0]

            # 步骤3: 检索
            store = get_faiss_store("kb_chunks")
            results = store.search(dense_vec, limit=5)

            logger.info(f"✅ HyDE 检索完成: 召回 {len(results)} 条")
            return {
                "hyde_embedding_chunks": results,
                "hyde_doc": hyde_doc,
            }

        except Exception as e:
            logger.exception(f"HyDE 检索失败: {e}")
            return {"hyde_embedding_chunks": [], "hyde_doc": ""}
