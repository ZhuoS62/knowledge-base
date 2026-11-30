"""
节点4: RRF 倒数排名融合 - 合并多路检索结果
"""
from typing import List, Dict, Any, Tuple
from backend.app.core.logger import logger
from backend.app.agent.query.node_base import NodeBase
from backend.app.agent.query.state import QueryGraphState


class NodeRrf(NodeBase):
    name: str = "node_rrf"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        vector_chunks = state.get("embedding_chunks") or []
        hyde_chunks = state.get("hyde_embedding_chunks") or []

        # 归一化输入
        search_sources = {
            "vector": (self._normalize(vector_chunks), 1.0),
            "hyde": (self._normalize(hyde_chunks), 1.0),
        }

        rrf_inputs = list(search_sources.values())
        rrf_results = self._rrf_merge(rrf_inputs, k=60, max_results=10)

        rrf_chunks = [doc for doc, _ in rrf_results]
        scores = [s for _, s in rrf_results]
        logger.info(f"🔀 RRF 融合完成: {len(rrf_chunks)} 条, 分数范围 [{min(scores):.4f}, {max(scores):.4f}]")

        state["rrf_chunks"] = rrf_chunks
        return state

    def _normalize(self, chunks: List[Dict]) -> List[Dict]:
        """统一化为标准格式"""
        result = []
        for doc in (chunks or []):
            if not isinstance(doc, dict):
                continue
            entity = doc.get("entity", doc)
            if entity:
                result.append(entity)
        return result

    def _rrf_merge(self, rrf_inputs, k: int = 60, max_results: int = 10) -> List[Tuple[Dict, float]]:
        """RRF 算法融合"""
        chunk_scores = {}
        chunk_data = {}

        for docs, weight in rrf_inputs:
            for rank, doc in enumerate(docs, start=1):
                chunk_id = doc.get("chunk_id") or doc.get("title") or str(rank)
                chunk_scores[chunk_id] = chunk_scores.get(chunk_id, 0.0) + weight / (k + rank)
                chunk_data.setdefault(chunk_id, doc)

        sorted_results = sorted(
            [(chunk_data[cid], score) for cid, score in chunk_scores.items()],
            key=lambda x: x[1],
            reverse=True,
        )

        return sorted_results[:max_results] if max_results else sorted_results
