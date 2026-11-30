"""
向量嵌入工具 - 调用 DashScope Embedding API 生成向量
"""
from typing import List, Dict
from openai import OpenAI
from backend.app.core.config import config
from backend.app.core.logger import logger


_embedding_client = None


def get_embedding_client() -> OpenAI:
    """获取 Embedding 客户端（单例）"""
    global _embedding_client
    if _embedding_client is None:
        _embedding_client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_API_BASE,
        )
    return _embedding_client


def generate_embeddings(texts: List[str]) -> Dict:
    """
    为文本列表生成稠密向量
    返回 {"dense": [[float, ...], ...], "sparse": [{int: float}, ...]}

    注意：DashScope text-embedding-v4 只返回稠密向量，
    稀疏向量我们用简单的词频统计模拟（用于混合检索演示）
    """
    if not texts:
        logger.warning("generate_embeddings: 输入文本列表为空")
        return {"dense": [], "sparse": []}

    client = get_embedding_client()

    try:
        resp = client.embeddings.create(
            model=config.EMBEDDING_MODEL,
            input=texts,
        )
        dense_vectors = [d.embedding for d in resp.data]
        logger.debug(f"生成 {len(dense_vectors)} 个稠密向量, 维度={len(dense_vectors[0])}")

        # 模拟稀疏向量（基于词频统计）
        sparse_vectors = _build_sparse_vectors(texts)

        return {"dense": dense_vectors, "sparse": sparse_vectors}

    except Exception as e:
        logger.error(f"生成向量失败: {e}")
        raise


def _build_sparse_vectors(texts: List[str]) -> List[Dict[int, float]]:
    """
    模拟稀疏向量（简化版 BM25 词频统计）
    在实际项目中，BGE-M3 模型会同时输出真正的稀疏向量
    """
    import re
    from collections import Counter

    sparse_list = []
    for text in texts:
        words = re.findall(r"[\u4e00-\u9fff]+|[a-zA-Z]+", text.lower())
        word_counts = Counter(words)
        total = sum(word_counts.values()) or 1
        sparse_vec = {hash(w) % 100000: c / total for w, c in word_counts.items()}
        sparse_list.append(sparse_vec)

    return sparse_list
