"""
导入流程节点基类
"""
from abc import ABC, abstractmethod
from backend.app.core.logger import logger
from backend.app.agent.ingest.state import ImportGraphState


class NodeBase(ABC):
    """
    导入流程节点基类
    提供统一的日志输出、异常处理
    子类必须覆盖 name 属性并实现 process 方法
    """

    name: str = "base_node"

    def __init__(self):
        if self.name == "base_node":
            raise ValueError(f"子类 {self.__class__.__name__} 必须覆盖 name 类属性")

    def __call__(self, state: ImportGraphState) -> ImportGraphState:
        logger.info(f"{'='*20}【{self.name}】启动{'='*20}")

        try:
            state = self.process(state)
            logger.info(f"{'='*20}【{self.name}】完成{'='*20}")
            return state
        except Exception as e:
            logger.exception(f"【{self.name}】执行失败: {e}")
            raise

    @abstractmethod
    def process(self, state: ImportGraphState) -> ImportGraphState:
        """节点核心逻辑，子类必须实现"""
        pass
