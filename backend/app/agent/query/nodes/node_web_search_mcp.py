"""
节点: MCP网络搜索 - 调用百炼联网搜索补充实时信息
"""
import asyncio
import json
import os
from agents.mcp import MCPServerStreamableHttp
from backend.app.core.logger import logger
from backend.app.agent.query.node_base import NodeBase
from backend.app.agent.query.state import QueryGraphState


class NodeWebSearchMcp(NodeBase):
    name: str = "node_web_search_mcp"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        query = state.get("rewritten_query") or state.get("original_query", "")
        docs = []

        if query:
            try:
                result = asyncio.run(self._mcp_call(query))
                if result:
                    pages = json.loads(result.content[0].text).get("pages") or []
                    for item in pages:
                        snippet = (item.get("snippet") or "").strip()
                        url = (item.get("url") or "").strip()
                        title = (item.get("title") or "").strip()
                        if not snippet:
                            continue
                        docs.append({"title": title, "url": url, "snippet": snippet})
                    logger.info(f"🌐 网络搜索: 召回 {len(docs)} 条")
            except Exception as e:
                logger.warning(f"网络搜索失败: {e}")

        return {"web_search_docs": docs}

    async def _mcp_call(self, query):
        api_key = os.getenv("OPENAI_API_KEY", "")
        base_url = os.getenv("MCP_DASHSCOPE_BASE_URL",
                             "https://dashscope.aliyuncs.com/api/v1/mcps/WebSearch/mcp")

        search_mcp = MCPServerStreamableHttp(
            name="search_mcp",
            params={
                "url": base_url,
                "headers": {"Authorization": f"Bearer {api_key}"},
                "timeout": 10,
            },
            cache_tools_list=True,
            max_retry_attempts=2,
        )

        try:
            await search_mcp.connect()
            result = await search_mcp.call_tool(
                tool_name="bailian_web_search",
                arguments={"query": query, "count": 3},
            )
            return result
        finally:
            await search_mcp.cleanup()
