"""
配置管理 - 从 .env 文件加载所有配置项
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """统一配置类，所有配置从环境变量读取"""

    # LLM
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_API_BASE: str = os.getenv("OPENAI_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    LLM_DEFAULT_MODEL: str = os.getenv("LLM_DEFAULT_MODEL", "qwen-flash")
    LLM_DEFAULT_TEMPERATURE: float = float(os.getenv("LLM_DEFAULT_TEMPERATURE", "0.1"))
    VL_MODEL: str = os.getenv("VL_MODEL", "qwen3-vl-flash")

    # Embedding
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")
    EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "1024"))

    # Rerank
    TEXT_RERANK_MODEL: str = os.getenv("TEXT_RERANK_MODEL", "qwen3-rerank")

    # Paths
    FAISS_INDEX_DIR: str = os.getenv("FAISS_INDEX_DIR", "./data/faiss_index")
    OUTPUT_DIR: str = os.getenv("OUTPUT_DIR", "./output")


config = Config()
