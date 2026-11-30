"""
节点5: Rerank 重排序 - 对融合结果进行精确打分和动态截断
"""
from typing import List, Dict, Any
import requests
from backend.app.core.config import config
from backend.app.core.logger import logger
from backend.app.agent.query.node_base import NodeBase
from backend.app.agent.query.state import QueryGraphState

RERANK_MAX_TOPK = 10
RERANK_MIN_TOPK = 3
RERANK_GAP_ABS = 0.5
RERANK_GAP_RATIO = 0.25


class NodeRerank(NodeBase):
    name: str = "node_rerank"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        user_query = state.get("rewritten_query") or state.get("original_query", "")

        # 1. 合并 RRF 结果
        merged_docs = self._merge_docs(state)

        # 2. Rerank 打分
        scored_docs = self._rerank(user_query, merged_docs)

        # 3. 断崖截断
        cutoff_docs = self._cliff_cutoff(scored_docs)

        state["reranked_docs"] = cutoff_docs
        logger.info(f"📊 Rerank 完成: {len(scored_docs)} 条 → 截断后 {len(cutoff_docs)} 条")
        return state

    def _merge_docs(self, state: QueryGraphState) -> List[Dict]:
        """合并本地 RRF 结果 + 网络搜索结果"""
        docs = []
        for chunk in (state.get("rrf_chunks") or []):
            if not isinstance(chunk, dict):
                continue
            docs.append({
                "content": chunk.get("content", ""),
                "title": chunk.get("title", ""),
                "chunk_id": chunk.get("chunk_id", ""),
                "source": "local",
                "url": "",
            })
        # 加入网络搜索结果
        for web in (state.get("web_search_docs") or []):
            if not isinstance(web, dict):
                continue
            docs.append({
                "content": web.get("snippet", ""),
                "title": web.get("title", ""),
                "chunk_id": None,
                "url": web.get("url", ""),
                "source": "web",
            })
        return docs

    def _rerank(self, query: str, docs: List[Dict]) -> List[Dict]:
        """调用 DashScope Rerank API 打分"""
        if not docs:
            return []

        try:
            documents = [d["content"][:2000] for d in docs]

            resp = requests.post(
                "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
                headers={
                    "Authorization": f"Bearer {config.OPENAI_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": config.TEXT_RERANK_MODEL,
                    "input": {
                        "query": query,
                        "documents": documents,
                    },
                    "parameters": {"top_n": min(len(docs), RERANK_MAX_TOPK)},
                },
                timeout=30,
            )

            result = resp.json()
            scores = result.get("output", {}).get("results", [])

            scored = []
            for i, doc in enumerate(docs):
                score = 0.0
                for r in scores:
                    if r.get("index") == i:
                        score = r.get("relevance_score", 0.0)
                        break
                scored.append({**doc, "score": score})

            scored.sort(key=lambda x: x.get("score", 0), reverse=True)
            return scored

        except Exception as e:
            logger.error(f"Rerank API 调用失败: {e}")
            # 降级：用 None 标记，断崖检测会跳过
            return [{**doc, "score": None} for doc in docs]

    def _cliff_cutoff(self, ranked_docs: List[Dict]) -> List[Dict]:
        """断崖检测动态截断"""
        if not ranked_docs:
            return []

        upper = min(RERANK_MAX_TOPK, len(ranked_docs))
        lower = min(RERANK_MIN_TOPK, upper)
        cutoff = upper

        for i in range(lower - 1, upper - 1):
            cur_score = ranked_docs[i].get("score")
            next_score = ranked_docs[i + 1].get("score")

            if cur_score is None or next_score is None:
                continue

            abs_gap = cur_score - next_score
            rel_gap = abs_gap / (abs(cur_score) + 1e-6)

            if abs_gap >= RERANK_GAP_ABS or rel_gap >= RERANK_GAP_RATIO:
                cutoff = i + 1
                logger.info(f"🔪 断崖截断: 位置 {cutoff}, abs_gap={abs_gap:.4f}")
                break

        return ranked_docs[:cutoff]
