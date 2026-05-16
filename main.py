"""
掌柜智库 - 主入口
用法: uv run python main.py
"""
import sys
from app.core.logger import logger


def main():
    print("""
╔══════════════════════════════════════════════════╗
║            🏪 掌柜智库 - 知识库系统              ║
║    RAG (检索增强生成) 企业级智能知识库            ║
╚══════════════════════════════════════════════════╝
    """)

    print("可用命令:")
    print("  1. 运行完整测试:  uv run python test_pipeline.py")
    print("  2. 运行导入测试:  uv run python test_import.py")
    print("  3. 运行查询测试:  uv run python test_query.py")
    print()
    print("⚠️  使用前请确保 .env 中配置了正确的 OPENAI_API_KEY")
    print()


if __name__ == "__main__":
    main()
