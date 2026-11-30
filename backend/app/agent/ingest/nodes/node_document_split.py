"""
节点3: 文档切分 - 将长文档切分为适合检索的 Chunk
"""
import json
import re
from pathlib import Path
from typing import List, Dict, Tuple
from langchain_text_splitters import RecursiveCharacterTextSplitter
from backend.app.core.logger import logger
from backend.app.agent.ingest.node_base import NodeBase
from backend.app.agent.ingest.state import ImportGraphState

MAX_CONTENT_LENGTH = 2000
MIN_CONTENT_LENGTH = 500


class NodeDocumentSplit(NodeBase):
    name: str = "node_document_split"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        content = state.get("md_content", "")
        file_title = state.get("file_title", "")

        if not content:
            raise ValueError("缺失参数: md_content")
        if not file_title:
            raise ValueError("缺失参数: file_title")

        # 统一换行符
        content = content.replace("\r\n", "\n").replace("\r", "\n")

        # 步骤1: 按标题初切
        sections, title_count, line_count = self._split_by_titles(content, file_title)
        logger.info(f"按标题粗切: {line_count}行 → {len(sections)}个章节, 标题数={title_count}")

        # 步骤2: 无标题兜底
        if title_count == 0:
            sections = [{"title": "全文", "content": content, "file_title": file_title}]

        # 步骤3: 精细化处理（长切短合）
        sections = self._refine_chunks(sections)
        logger.info(f"精细化处理完成: {len(sections)} 个 Chunk")

        # 备份到 JSON
        md_path = state.get("md_path", "")
        if md_path:
            backup_path = Path(md_path).parent / "chunks.json"
            with open(backup_path, "w", encoding="utf-8") as f:
                json.dump(sections, f, ensure_ascii=False, indent=2)

        state["chunks"] = sections
        return state

    def _split_by_titles(self, content: str, file_title: str) -> Tuple[List[Dict], int, int]:
        """按 Markdown 标题切分"""
        title_pattern = r'\s*#{1,6}\s+.+'
        lines = content.split("\n")
        sections = []
        title_count = 0
        current_title = file_title
        current_lines = []
        in_code_block = False
        code_block_marker = None

        def flush():
            if current_lines:
                sections.append({
                    "title": current_title,
                    "content": "\n".join(current_lines),
                    "file_title": file_title,
                })

        for line in lines:
            stripped = line.strip()
            # 代码块检测
            marker_match = re.match(r'^(`{3,}|~{3,})$', stripped)
            if marker_match:
                if not in_code_block:
                    in_code_block = True
                    code_block_marker = marker_match.group(1)
                elif stripped == code_block_marker:
                    in_code_block = False
                    code_block_marker = None
                current_lines.append(line)
                continue

            # 标题检测（不在代码块内）
            if (not in_code_block) and re.match(title_pattern, line):
                flush()
                current_title = stripped
                current_lines = [stripped]
                title_count += 1
            else:
                current_lines.append(line)

        flush()
        return sections, title_count, len(lines)

    def _refine_chunks(self, sections: List[Dict]) -> List[Dict]:
        """精细化：切分超长，合并过短"""
        # 切分超长
        refined = []
        for sec in sections:
            refined.extend(self._split_long(sec))

        # 合并过短
        merged = self._merge_short(refined)

        # 父标题兜底
        for sec in merged:
            if not sec.get("parent_title"):
                sec["parent_title"] = sec.get("title", "")

        return merged

    def _split_long(self, section: Dict) -> List[Dict]:
        """切分超长章节"""
        content = section.get("content", "")
        if len(content) <= MAX_CONTENT_LENGTH:
            return [section]

        title = section.get("title", "")
        prefix = f"{title}\n\n" if title else ""
        available_len = MAX_CONTENT_LENGTH - len(prefix)
        if available_len <= 0:
            return [section]

        body = content
        if title and body.lstrip().startswith(title):
            body = body[body.find(title) + len(title):].lstrip()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=available_len,
            chunk_overlap=0,
            separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " "],
        )

        sub_sections = []
        for idx, chunk in enumerate(splitter.split_text(body), start=1):
            text = chunk.strip()
            if not text:
                continue
            full_text = (prefix + text).strip()
            sub_sections.append({
                "title": f"{title}-{idx}" if title else f"chunk-{idx}",
                "content": full_text,
                "parent_title": title,
                "part": idx,
                "file_title": section.get("file_title"),
            })

        return sub_sections

    def _merge_short(self, sections: List[Dict]) -> List[Dict]:
        """合并过短 Chunk"""
        if not sections:
            return []

        merged = []
        current = None

        for sec in sections:
            if current is None:
                current = sec
                continue

            is_short = len(current["content"]) < MIN_CONTENT_LENGTH
            same_parent = current.get("parent_title") == sec.get("parent_title")

            if is_short and same_parent:
                parent = sec.get("parent_title", "")
                next_content = sec["content"]
                if parent and next_content.startswith(parent):
                    next_content = next_content[len(parent):].lstrip()
                current["content"] += "\n\n" + next_content
                if "part" in sec:
                    current["part"] = sec["part"]
            else:
                merged.append(current)
                current = sec

        if current is not None:
            merged.append(current)

        return merged
