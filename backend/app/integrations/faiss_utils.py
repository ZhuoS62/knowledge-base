"""
FAISS 向量库工具 - 替代 Milvus 的简化方案
"""
import os
import json
import pickle
from typing import List, Dict, Optional
import numpy as np
import faiss
from backend.app.core.logger import logger
from backend.app.core.config import config
from backend.app.core.paths import FAISS_INDEX_DIR


class FAISSVectorStore:
    """
    简易向量库，封装 FAISS 的索引操作
    支持：创建集合、插入数据、混合检索
    """

    def __init__(self, collection_name: str, dim: int = None):
        self.collection_name = collection_name
        self.dim = dim or config.EMBEDDING_DIM
        self.index: Optional[faiss.Index] = None
        self.metadata: List[Dict] = []  # 存储每条向量的元数据
        self._ensure_dir()

    def _ensure_dir(self):
        os.makedirs(FAISS_INDEX_DIR, exist_ok=True)

    @property
    def _index_path(self) -> str:
        return os.path.join(FAISS_INDEX_DIR, f"{self.collection_name}.faiss")

    @property
    def _meta_path(self) -> str:
        return os.path.join(FAISS_INDEX_DIR, f"{self.collection_name}.meta.json")

    def has_collection(self) -> bool:
        return os.path.exists(self._index_path)

    def create_collection(self):
        """创建 FAISS 索引（余弦相似度 = 内积 + L2归一化）"""
        self.index = faiss.IndexIDMap(faiss.IndexFlatIP(self.dim))
        self.metadata = []
        logger.info(f"创建 FAISS 集合: {self.collection_name}, 维度={self.dim}")

    def load(self):
        """加载已有索引"""
        if self.has_collection():
            self.index = faiss.read_index(self._index_path)
            with open(self._meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
            logger.info(f"加载 FAISS 集合: {self.collection_name}, 共 {self.index.ntotal} 条")
        else:
            self.create_collection()

    def save(self):
        """保存索引和元数据到磁盘"""
        if self.index is not None:
            faiss.write_index(self.index, self._index_path)
            with open(self._meta_path, "w", encoding="utf-8") as f:
                json.dump(self.metadata, f, ensure_ascii=False, indent=2)
            logger.info(f"保存 FAISS 集合: {self.collection_name}, 共 {len(self.metadata)} 条")

    def insert(self, vectors: List[List[float]], metadata_list: List[Dict]):
        """插入向量和元数据"""
        if self.index is None:
            self.dim = len(vectors[0])
            self.create_collection()

        vectors_np = np.array(vectors, dtype=np.float32)
        # L2 归一化（使得内积等价于余弦相似度）
        faiss.normalize_L2(vectors_np)

        # FAISS IndexIDMap 需要提供 ID
        start_id = len(self.metadata)
        ids = np.arange(start_id, start_id + len(vectors), dtype=np.int64)

        self.index.add_with_ids(vectors_np, ids)
        # 存储向量以备后续重建索引
        for meta, vec in zip(metadata_list, vectors_np):
            meta["_vector"] = vec.tolist()
        self.metadata.extend(metadata_list)
        self.save()
        logger.info(f"插入 {len(vectors)} 条向量到 {self.collection_name}")

    def delete_by_filter(self, filter_expr: str):
        """根据条件删除（简化实现：删除 metadata 中匹配的全部数据并重建索引）"""
        # 解析简单的 filter: item_name=="xxx"
        import re
        match = re.search(r'item_name\s*==\s*"(.+?)"', filter_expr)
        if not match:
            logger.warning(f"无法解析过滤条件: {filter_expr}")
            return

        target = match.group(1)
        self.metadata = [m for m in self.metadata if m.get("item_name") != target]
        # 重建索引
        self._rebuild_index()
        logger.info(f"删除 item_name='{target}' 的数据, 剩余 {len(self.metadata)} 条")

    def _rebuild_index(self):
        """重建索引（批量删除后）"""
        if not self.metadata:
            self.create_collection()
            self.save()
            return

        # 尝试从 metadata 中提取向量
        vectors = []
        clean_meta = []
        for m in self.metadata:
            if "_vector" in m:
                vectors.append(m.pop("_vector"))
                clean_meta.append(m)

        if vectors:
            vectors_np = np.array(vectors, dtype=np.float32)
            faiss.normalize_L2(vectors_np)
            self.index = faiss.IndexIDMap(faiss.IndexFlatIP(self.dim))
            ids = np.arange(len(clean_meta), dtype=np.int64)
            self.index.add_with_ids(vectors_np, ids)
            self.metadata = clean_meta
            self.save()
        else:
            # 没有向量数据，只能清空重建
            logger.warning("无法重建索引：metadata 中无 _vector，将清空集合")
            self.create_collection()
            self.metadata = []
            self.save()

    def search(
        self,
        vector: List[float],
        limit: int = 5,
        expr: str = None,
    ) -> List[Dict]:
        """
        向量检索（稠密向量）
        返回: [{"chunk_id": ..., "content": ..., "score": ..., ...}, ...]
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        query_np = np.array([vector], dtype=np.float32)
        faiss.normalize_L2(query_np)

        scores, indices = self.index.search(query_np, limit)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or idx >= len(self.metadata):
                continue
            meta = dict(self.metadata[idx])
            # 转化为与笔记一致的格式
            result = {
                "id": int(idx),
                "distance": float(score),
                "entity": meta,
            }
            results.append(result)

        return results


# ==================== 全局单例管理 ====================
_stores: Dict[str, FAISSVectorStore] = {}


def get_faiss_store(collection_name: str) -> FAISSVectorStore:
    """获取 FAISS 集合实例（懒加载）"""
    if collection_name not in _stores:
        store = FAISSVectorStore(collection_name)
        store.load()
        _stores[collection_name] = store
    return _stores[collection_name]
