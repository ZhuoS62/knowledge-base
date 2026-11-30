"""
节点6: 答案输出 - 构建 Prompt 并生成最终答案
"""
from typing import List, Dict
from backend.app.core.logger import logger
from backend.app.agent.query.node_base import NodeBase
from backend.app.agent.query.state import QueryGraphState
from backend.app.integrations.llm_utils import get_llm_client
from backend.app.agent.prompt_utils import load_prompt
from backend.app.services.history_utils import save_chat_message

MAX_CONTEXT_CHARS = 8000


class NodeAnswerOutput(NodeBase):
    name: str = "node_answer_output"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        # 阶段1: 检查是否已有答案
        if state.get("answer"):
            logger.info("已有预设答案，直接输出")
            return state

        # 阶段2: 构建 Prompt
        prompt = self._build_prompt(state)
        state["prompt"] = prompt

        # 阶段3: 调用 LLM 生成答案
        is_stream = state.get("is_stream", False)
        llm = get_llm_client()

        if is_stream:
            final_text = ""
            try:
                for chunk in llm.stream(prompt):
                    delta = getattr(chunk, "content", "") or ""
                    if delta:
                        final_text += delta
                state["answer"] = final_text
            except Exception as e:
                logger.error(f"流式生成失败: {e}")
                state["answer"] = "抱歉，生成回答时出现错误。"
        else:
            try:
                response = llm.invoke(prompt)
                state["answer"] = response.content
            except Exception as e:
                logger.error(f"生成回答失败: {e}")
                state["answer"] = "抱歉，生成回答时出现错误。"

        # 阶段4: 保存到历史
        session_id = state.get("session_id", "default")
        answer = state.get("answer", "")
        image_urls = self._extract_images(state.get("reranked_docs") or [])

        if answer:
            save_chat_message(
                session_id, "assistant", answer,
                item_names=state.get("item_names", []),
                image_urls=image_urls,
            )

        logger.info(f"💬 答案生成完成: {len(answer)} 字符")
        return state

    def _build_prompt(self, state: QueryGraphState) -> str:
        """构建 LLM 提示词"""
        question = state.get("rewritten_query") or state.get("original_query", "")
        item_names = state.get("item_names", [])
        item_names_str = ", ".join(item_names) if item_names else "无指定产品"

        # 格式化参考文档
        context_str = self._format_docs(state.get("reranked_docs") or [], MAX_CONTEXT_CHARS)

        # 格式化历史
        history_str = self._format_history(state.get("history") or [], 2000)

        prompt = load_prompt(
            "answer_out",
            context=context_str or "无参考内容",
            history=history_str or "暂无历史对话",
            item_names=item_names_str,
            question=question,
        )
        return prompt

    def _format_docs(self, docs: List[Dict], char_budget: int) -> str:
        """格式化参考文档"""
        lines = []
        used = 0
        for idx, doc in enumerate(docs, start=1):
            content = doc.get("content", "")
            title = doc.get("title", "")
            score = doc.get("score")
            score_str = f"[score={score:.4f}]" if score is not None else ""

            entry = f"[{idx}] [title={title}] {score_str}\n{content}"

            if used + len(entry) > char_budget:
                break

            lines.append(entry)
            used += len(entry) + 2

        return "\n\n".join(lines)

    def _format_history(self, history: List[Dict], char_budget: int) -> str:
        """格式化历史对话"""
        lines = []
        used = 0
        role_map = {"user": "用户", "assistant": "助手"}

        for msg in history:
            role = msg.get("role", "")
            text = msg.get("text", "")
            if not text or role not in role_map:
                continue
            line = f"{role_map[role]}: {text}"
            if used + len(line) > char_budget:
                break
            lines.append(line)
            used += len(line) + 1

        return "\n".join(lines)

    def _extract_images(self, docs: List[Dict]) -> List[str]:
        """从文档中提取图片 URL"""
        import re
        images = []
        seen = set()
        md_img_pattern = re.compile(r'!\[.*?\]\((.*?)\)')

        for doc in docs:
            # 检查 Markdown 正文中的图片
            text = doc.get("content", "")
            matches = md_img_pattern.findall(text)
            for img_url in matches:
                img_url = img_url.strip()
                if img_url and img_url not in seen:
                    seen.add(img_url)
                    images.append(img_url)

            # 检查 url 字段
            url = doc.get("url", "").strip()
            if url and url.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.webp')):
                if url not in seen:
                    seen.add(url)
                    images.append(url)

        return images
