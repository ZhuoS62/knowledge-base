"""
查询流程节点基类
"""
from abc import ABC, abstractmethod
from backend.app.core.logger import logger
from backend.app.agent.query.state import QueryGraphState


class NodeBase(ABC):
    """查询流程节点基类"""

    name: str = "base_node"

    def __init__(self):
        if self.name == "base_node":
            raise ValueError(f"子类 {self.__class__.__name__} 必须覆盖 name 类属性")

    def __call__(self, state: QueryGraphState) -> QueryGraphState:
        logger.info(f"{'='*20}【{self.name}】启动{'='*20}")

        try:
            state = self.process(state)
            logger.info(f"{'='*20}【{self.name}】完成{'='*20}")
            return state
        except Exception as e:
            logger.exception(f"【{self.name}】执行失败: {e}")
            raise

    @abstractmethod
    def process(self, state: QueryGraphState) -> QueryGraphState:
        pass
