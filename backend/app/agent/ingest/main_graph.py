"""
导入流程主图 - 用 LangGraph 串联所有导入节点
"""
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from backend.app.core.logger import logger
from backend.app.agent.ingest.state import ImportGraphState
from backend.app.agent.ingest.nodes.node_entry import NodeEntry
from backend.app.agent.ingest.nodes.node_pdf_to_md import NodePdfToMd
from backend.app.agent.ingest.nodes.node_document_split import NodeDocumentSplit
from backend.app.agent.ingest.nodes.node_item_name_recognition import NodeItemNameRecognition
from backend.app.agent.ingest.nodes.node_bge_embedding import NodeBgeEmbedding
from backend.app.agent.ingest.nodes.node_import_faiss import NodeImportFaiss


class KBImportWorkflow:
    """知识库导入工作流"""

    def __init__(self):
        self.workflow = StateGraph(ImportGraphState)
        self._init_nodes()
        self._register_nodes()
        self._setup_routes()
        self._compiled_app = None

    def _init_nodes(self):
        self.node_entry = NodeEntry()
        self.node_pdf_to_md = NodePdfToMd()
        self.node_document_split = NodeDocumentSplit()
        self.node_item_name_recognition = NodeItemNameRecognition()
        self.node_bge_embedding = NodeBgeEmbedding()
        self.node_import_faiss = NodeImportFaiss()

    def _register_nodes(self):
        self.workflow.add_node("node_entry", self.node_entry)
        self.workflow.add_node("node_pdf_to_md", self.node_pdf_to_md)
        self.workflow.add_node("node_document_split", self.node_document_split)
        self.workflow.add_node("node_item_name_recognition", self.node_item_name_recognition)
        self.workflow.add_node("node_bge_embedding", self.node_bge_embedding)
        self.workflow.add_node("node_import_faiss", self.node_import_faiss)

    def _route_after_entry(self, state: ImportGraphState) -> str:
        if state.get("is_pdf_read_enabled"):
            return "node_pdf_to_md"
        elif state.get("is_md_read_enabled"):
            return "node_document_split"
        else:
            return END

    def _setup_routes(self):
        self.workflow.set_entry_point("node_entry")

        self.workflow.add_conditional_edges(
            "node_entry",
            self._route_after_entry,
            {
                "node_pdf_to_md": "node_pdf_to_md",
                "node_document_split": "node_document_split",
                END: END,
            },
        )

        # PDF → 切分 → 识别 → 向量化 → FAISS
        self.workflow.add_edge("node_pdf_to_md", "node_document_split")
        self.workflow.add_edge("node_document_split", "node_item_name_recognition")
        self.workflow.add_edge("node_item_name_recognition", "node_bge_embedding")
        self.workflow.add_edge("node_bge_embedding", "node_import_faiss")
        self.workflow.add_edge("node_import_faiss", END)

    def compile(self):
        if not self._compiled_app:
            self._compiled_app = self.workflow.compile()
        return self._compiled_app

    def run(self, initial_state: ImportGraphState, stream: bool = False):
        if not self._compiled_app:
            self.compile()
        if stream:
            return self._compiled_app.stream(initial_state)
        else:
            return self._compiled_app.invoke(initial_state)
