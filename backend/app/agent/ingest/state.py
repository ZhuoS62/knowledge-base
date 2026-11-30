"""
导入流程状态类型定义
"""
from typing import List, TypedDict
import copy


class ImportGraphState(TypedDict, total=False):
    """导入流程图状态 - 包含整个导入流程中传递的所有数据"""

    # 任务标识
    task_id: str

    # 控制标志
    is_md_read_enabled: bool
    is_pdf_read_enabled: bool

    # 路径信息
    import_file_path: str
    file_dir: str
    pdf_path: str
    md_path: str

    # 文件信息
    file_title: str
    item_name: str

    # 中间数据
    md_content: str
    chunks: List


GRAPH_DEFAULT_STATE: ImportGraphState = {
    "task_id": "",
    "is_pdf_read_enabled": False,
    "is_md_read_enabled": False,
    "file_dir": "",
    "import_file_path": "",
    "pdf_path": "",
    "md_path": "",
    "file_title": "",
    "md_content": "",
    "chunks": [],
    "item_name": "",
}


def create_default_state(**overrides) -> ImportGraphState:
    """创建默认状态，支持字段覆盖"""
    state = copy.deepcopy(GRAPH_DEFAULT_STATE)
    state.update(overrides)
    return state


def get_default_state() -> ImportGraphState:
    """获取默认状态的深拷贝"""
    return copy.deepcopy(GRAPH_DEFAULT_STATE)
