"""
端到端测试脚本 - 测试完整的导入+查询流程

使用方法：
1. 先在 .env 文件中配置正确的 OPENAI_API_KEY
2. 运行: uv run python -m scripts.smoke_pipeline
"""
import os
import sys
import uuid

from backend.app.core.logger import logger
from backend.app.core.paths import DOCS_DIR, OUTPUT_DIR

# ==================== 第1步: 测试导入流程 ====================
def test_import():
    """测试文档导入流程"""
    from backend.app.agent.ingest.main_graph import KBImportWorkflow
    from backend.app.agent.ingest.state import create_default_state

    pdf_file = os.path.join(DOCS_DIR, "hl3040网络说明书.pdf")

    if not os.path.exists(pdf_file):
        logger.error(f"测试文件不存在: {pdf_file}")
        return False

    output_dir = os.path.join(OUTPUT_DIR, "test_import")
    os.makedirs(output_dir, exist_ok=True)

    logger.info("=" * 60)
    logger.info("📥 开始测试导入流程")
    logger.info(f"   文件: {pdf_file}")
    logger.info(f"   输出目录: {output_dir}")
    logger.info("=" * 60)

    # 初始化状态
    init_state = create_default_state(
        task_id=f"test_{uuid.uuid4().hex[:8]}",
        import_file_path=pdf_file,
        file_dir=output_dir,
    )

    # 执行工作流
    workflow = KBImportWorkflow()
    final_state = workflow.run(init_state)

    # 输出结果
    logger.info("=" * 60)
    logger.info("📥 导入流程完成")
    logger.info(f"   文件标题: {final_state.get('file_title', 'N/A')}")
    logger.info(f"   识别产品: {final_state.get('item_name', 'N/A')}")
    logger.info(f"   Chunk 数量: {len(final_state.get('chunks', []))}")
    logger.info(f"   MD 路径: {final_state.get('md_path', 'N/A')}")
    logger.info("=" * 60)

    return True


# ==================== 第2步: 测试查询流程 ====================
def test_query():
    """测试查询流程"""
    from backend.app.agent.query.main_graph import KBQueryWorkflow
    from backend.app.agent.query.state import create_default_state

    session_id = f"sess_{uuid.uuid4().hex[:8]}"

    # 可以改成你想问的问题
    test_questions = [
        "hl3040打印机怎么连接网络？",
        "这款设备的IP地址怎么设置？",
    ]

    for i, question in enumerate(test_questions, 1):
        logger.info("=" * 60)
        logger.info(f"🔍 测试查询 [{i}/{len(test_questions)}]: {question}")
        logger.info("=" * 60)

        init_state = create_default_state(
            task_id=f"query_{uuid.uuid4().hex[:8]}",
            session_id=session_id,
            original_query=question,
            is_stream=False,
        )

        workflow = KBQueryWorkflow()

        # 流式查看每个节点的执行
        for chunk in workflow.run(init_state, stream=True):
            for node_name, node_result in chunk.items():
                logger.info(f"  ✅ 节点完成: {node_name}")

        # 最终状态
        final_state = workflow.run(init_state)
        answer = final_state.get("answer", "无答案")
        logger.info(f"\n📝 最终答案:\n{answer[:500]}...")
        logger.info("=" * 60)

    return True


# ==================== 第3步: 查看 FAISS 数据 ====================
def show_faiss_stats():
    """查看 FAISS 向量库状态"""
    from backend.app.integrations.faiss_utils import get_faiss_store

    store = get_faiss_store("kb_chunks")
    if store.has_collection() and store.index:
        logger.info(f"📊 FAISS 向量库状态:")
        logger.info(f"   集合: kb_chunks")
        logger.info(f"   总向量数: {store.index.ntotal}")
        logger.info(f"   元数据数: {len(store.metadata)}")
    else:
        logger.info("📊 FAISS 向量库为空（尚未导入文档）")


# ==================== 主流程 ====================
if __name__ == "__main__":
    print("\n" + "🏪 掌柜智库 - 端到端测试".center(60, "="))
    print()

    # 第1步: 检查配置
    from backend.app.core.config import config
    if not config.OPENAI_API_KEY or config.OPENAI_API_KEY == "sk-your-key-here":
        print("❌ 请先在 .env 文件中配置正确的 OPENAI_API_KEY")
        print("   打开 knowledge_base/.env 文件，将 sk-your-key-here 替换为你的 DashScope API Key")
        sys.exit(1)

    print(f"✅ API 配置检查通过")
    print(f"   Model: {config.LLM_DEFAULT_MODEL}")
    print(f"   Embedding: {config.EMBEDDING_MODEL}")
    print()

    # 第2步: 查看 FAISS 状态
    show_faiss_stats()
    print()

    # 第3步: 导入测试文档
    print("📥 第3步: 导入文档...")
    if test_import():
        print("✅ 导入成功!\n")
    else:
        print("❌ 导入失败，请检查错误信息\n")
        sys.exit(1)

    # 第4步: 再次查看 FAISS 状态
    show_faiss_stats()
    print()

    # 第5步: 测试查询
    print("🔍 第5步: 测试查询...")
    test_query()

    print("\n" + "=" * 60)
    print("🎉 端到端测试完成!")
    print("=" * 60)
