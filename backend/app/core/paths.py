"""
项目路径常量
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"
OUTPUT_DIR = PROJECT_ROOT / "output"
FAISS_INDEX_DIR = DATA_DIR / "faiss_index"
PROMPTS_DIR = Path(__file__).resolve().parents[1] / "agent" / "prompts"

FRONTEND_FEATURES_DIR = PROJECT_ROOT / "frontend" / "src" / "features"
