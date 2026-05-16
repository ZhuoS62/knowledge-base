"""
项目路径常量
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"
OUTPUT_DIR = PROJECT_ROOT / "output"
FAISS_INDEX_DIR = DATA_DIR / "faiss_index"
PROMPTS_DIR = PROJECT_ROOT / "app" / "prompts"
