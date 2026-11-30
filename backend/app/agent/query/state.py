"""
查询流程状态类型定义
"""
from typing import List, TypedDict
import copy


class QueryGraphState(TypedDict, total=False):
    """查询流程状态 - 包含查询过程中的所有数据"""

    task_id: str
    session_id: str
    username: str
    original_query: str

    # 检索中间数据
    embedding_chunks: list
    hyde_embedding_chunks: list
    web_search_docs: list

    # 排序数据
    rrf_chunks: list
    reranked_docs: list

    # 生成数据
    prompt: str
    answer: str

    # 辅助信息
    item_names: List[str]
    rewritten_query: str
    history: list
    is_stream: bool
    hyde_doc: str


GRAPH_DEFAULT_STATE: QueryGraphState = {
    "task_id": "",
    "session_id": "",
    "username": "default",
    "original_query": "",
    "embedding_chunks": [],
    "hyde_embedding_chunks": [],
    "web_search_docs": [],
    "rrf_chunks": [],
    "reranked_docs": [],
    "prompt": "",
    "answer": "",
    "item_names": [],
    "rewritten_query": "",
    "history": [],
    "is_stream": False,
    "hyde_doc": "",
}


def create_default_state(**overrides) -> QueryGraphState:
    state = copy.deepcopy(GRAPH_DEFAULT_STATE)
    state.update(overrides)
    return state


def get_default_state() -> QueryGraphState:
    return copy.deepcopy(GRAPH_DEFAULT_STATE)
