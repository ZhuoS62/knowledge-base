"""
节点1: 产品确认 - 从用户问题中提取商品名并确认
"""
import json
from typing import Dict, List
from langchain_core.messages import SystemMessage, HumanMessage
from backend.app.core.logger import logger
from backend.app.agent.query.node_base import NodeBase
from backend.app.agent.query.state import QueryGraphState
from backend.app.integrations.llm_utils import get_llm_client
from backend.app.agent.prompt_utils import load_prompt
from backend.app.services.history_utils import save_chat_message, get_recent_messages, update_message_item_names
from backend.app.integrations.embedding_utils import generate_embeddings
from backend.app.integrations.faiss_utils import get_faiss_store


class NodeItemNameConfirm(NodeBase):
    name: str = "node_item_name_confirm"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        session_id = state.get("session_id", "").strip()
        original_query = state.get("original_query", "").strip()

        if not session_id:
            raise ValueError("缺失参数: session_id")
        if not original_query:
            raise ValueError("缺失参数: original_query")

        # 1. 读取历史
        uname = state.get("username", "default")
        history = get_recent_messages(session_id, username=uname)
        state["history"] = history

        # 2. 保存用户消息
        msg_id = save_chat_message(session_id, "user", original_query, username=uname)

        # 3. 快速匹配：如果上轮助手给出了候选列表，直接从用户回复中匹配
        quick_match = None
        for msg in reversed(history):
            if msg.get("role") == "assistant" and "您是想问以下哪个产品" in msg.get("text", ""):
                import re
                m = re.search(r'以下哪个产品[：:]\s*(.+?)[？?]', msg.get("text", ""))
                if m:
                    opts = [x.strip() for x in m.group(1).split('、') if x.strip()]
                    # 数字匹配：用户说"第一个"、"第二个"
                    num_match = re.search(r'第\s*([一二三四五\d]+)\s*个', original_query)
                    if num_match:
                        num_map = {'一':'1','二':'2','三':'3','四':'4','五':'5'}
                        n = num_map.get(num_match.group(1), num_match.group(1))
                        idx = int(n) - 1
                        if 0 <= idx < len(opts):
                            quick_match = opts[idx]
                            break
                    # 字符串包含匹配
                    for opt in opts:
                        if opt and opt in original_query:
                            quick_match = opt
                            break
                break

        if quick_match:
            logger.info(f"快速匹配确认: {quick_match}")
            state["item_names"] = [quick_match]
            state["rewritten_query"] = original_query
            align_result = {"confirmed_item_names": [quick_match], "options": []}
        else:
            # 3. LLM 提取信息（商品名 + 改写问题）
            extract_res = self._extract_info(original_query, history)
            item_names = extract_res.get("item_names", [])
            rewritten_query = extract_res.get("rewritten_query", original_query)
            state["rewritten_query"] = rewritten_query
            state["item_names"] = item_names

            # 4. 向量对齐（在 FAISS 中搜索标准商品名）
            align_result = {}
            if item_names:
                align_result = self._align_item_names(item_names)

        # 5. 检查确认状态
        self._check_confirmation(state, align_result, history)

        # 6. 写入历史
        rew_q = state.get("rewritten_query", original_query)
        save_chat_message(
            session_id, "user", original_query,
            username=uname,
            rewritten_query=rew_q,
            item_names=state.get("item_names", []),
            message_id=msg_id,
        )

        if state.get("answer"):
            save_chat_message(
                session_id, "assistant", state["answer"],
                username=uname,
                item_names=state.get("item_names", []),
            )

        return state

    def _extract_info(self, query: str, history: List[Dict]) -> Dict:
        """LLM 提取商品名和改写问题"""
        try:
            history_text = ""
            for msg in history[-6:]:  # 取最近6条
                history_text += f"{msg['role']}: {msg['text']}\n"

            prompt = load_prompt("rewritten_query_and_itemnames", history_text=history_text, query=query)

            llm = get_llm_client(json_mode=True)
            messages = [
                SystemMessage(content="你是一个专业的客服助手，擅长理解用户意图和提取关键信息。请直接返回JSON格式结果。"),
                HumanMessage(content=prompt),
            ]
            response = llm.invoke(messages)
            content = response.content

            if content.startswith("```json"):
                content = content.replace("```json", "").replace("```", "")
            content = content.strip()

            result = json.loads(content)
            return {
                "item_names": result.get("item_names", []),
                "rewritten_query": result.get("rewritten_query", query),
            }
        except Exception as e:
            logger.error(f"LLM 提取失败: {e}")
            return {"item_names": [], "rewritten_query": query}

    def _align_item_names(self, item_names: List[str]) -> Dict:
        """在 FAISS 中搜索标准商品名"""
        store = get_faiss_store("kb_chunks")
        if not store.has_collection() or store.index is None or store.index.ntotal == 0:
            logger.warning("FAISS 中暂无数据，跳过商品名对齐")
            return {"confirmed_item_names": item_names, "options": []}

        confirmed = []
        options = []

        for name in item_names:
            embeddings = generate_embeddings([name])
            dense_vec = embeddings["dense"][0]
            results = store.search(dense_vec, limit=5)

            high_matches = []
            for r in results:
                entity = r.get("entity", {})
                score = r.get("distance", 0)
                matched_name = entity.get("item_name", "")
                if score > 0.85 and matched_name:
                    high_matches.append(matched_name)
                elif score >= 0.6 and matched_name:
                    if matched_name not in options:
                        options.append(matched_name)

            if high_matches:
                # 优先选匹配原始名称的
                picked = None
                for m in high_matches:
                    if m == name:
                        picked = m
                        break
                if not picked:
                    picked = high_matches[0]
                confirmed.append(picked)
            elif not high_matches and not options:
                pass  # 低于 0.6，丢弃

        return {
            "confirmed_item_names": list(set(confirmed)),
            "options": list(set(options)),
        }

    def _check_confirmation(self, state: QueryGraphState, align_result: Dict, history: List[Dict]):
        """根据对齐结果更新 state"""
        confirmed = align_result.get("confirmed_item_names", [])
        options = align_result.get("options", [])

        # 只有一个候选且无确认 → 自动升级为确认
        if not confirmed and len(options) == 1:
            confirmed = options
            options = []

        if confirmed:
            # 分支A: 已确认
            ids_to_update = []
            for msg in history:
                if not msg.get("item_names"):
                    mid = msg.get("_id")
                    if mid:
                        ids_to_update.append(str(mid))
            if ids_to_update:
                update_message_item_names(ids_to_update, confirmed, username=state.get("username", "default"))

            state["item_names"] = confirmed
            if state.get("answer"):
                state["answer"] = ""
        elif options:
            # 分支B: 有候选，反问用户
            options_str = "、".join(options[:3])
            state["answer"] = f"您是想问以下哪个产品：{options_str}？请明确一下型号。"
            state["item_names"] = []
        else:
            # 分支C: 无结果 → 不阻塞，继续搜索（不带产品过滤）
            pass
