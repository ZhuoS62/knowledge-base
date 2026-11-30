"""
大模型客户端工具 - 统一的 LLM 调用封装
"""
from langchain_openai import ChatOpenAI
from backend.app.core.config import config
from backend.app.core.logger import logger


def get_llm_client(
    model: str = None,
    temperature: float = None,
    json_mode: bool = False,
) -> ChatOpenAI:
    """
    获取 LangChain 兼容的 LLM 客户端
    """
    model = model or config.LLM_DEFAULT_MODEL
    temperature = temperature if temperature is not None else config.LLM_DEFAULT_TEMPERATURE

    kwargs = dict(
        model=model,
        temperature=temperature,
        openai_api_key=config.OPENAI_API_KEY,
        openai_api_base=config.OPENAI_API_BASE,
    )

    if json_mode:
        kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}

    logger.debug(f"创建 LLM 客户端: model={model}, temperature={temperature}")
    return ChatOpenAI(**kwargs)
