"""
节点2: PDF转Markdown - 使用 PyMuPDF 提取文本
（原项目使用 MinerU API，此处用 PyMuPDF 简化替代）
"""
from pathlib import Path
import fitz  # PyMuPDF
from backend.app.core.logger import logger
from backend.app.agent.ingest.node_base import NodeBase
from backend.app.agent.ingest.state import ImportGraphState


class NodePdfToMd(NodeBase):
    name: str = "node_pdf_to_md"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        pdf_path = state.get("pdf_path", "").strip()
        file_dir = state.get("file_dir", "").strip()

        if not pdf_path:
            raise ValueError("缺失参数: pdf_path")

        pdf_path_obj = Path(pdf_path)
        if not pdf_path_obj.exists():
            raise FileNotFoundError(f"PDF 文件不存在: {pdf_path}")

        output_dir = Path(file_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 使用 PyMuPDF 提取文本
        logger.info(f"📖 开始解析 PDF: {pdf_path_obj.name}")
        doc = fitz.open(str(pdf_path_obj))

        md_lines = []
        for page_num, page in enumerate(doc, 1):
            text = page.get_text("text")
            if text.strip():
                md_lines.append(f"## 第{page_num}页\n\n{text.strip()}")

        doc.close()

        md_content = "\n\n".join(md_lines)
        file_title = state.get("file_title", pdf_path_obj.stem)
        md_file_name = f"{file_title}.md"
        md_path = output_dir / md_file_name

        # 保存 MD 文件
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_content)

        state["md_path"] = str(md_path)
        state["md_content"] = md_content
        logger.info(f"✅ PDF 解析完成: {md_path} (共 {len(md_content)} 字符)")

        return state
