import asyncio
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

# The existing store probes MongoDB at import time. Tests must not use a live database.
with patch("pymongo.MongoClient", side_effect=RuntimeError("offline test")):
    from backend.app.agent.ingest.main_graph import KBImportWorkflow
    from backend.app.agent.query.main_graph import KBQueryWorkflow
    from backend.app.api import routes
    from backend.app.core.paths import DOCS_DIR, FRONTEND_FEATURES_DIR, PROMPTS_DIR
    from backend.app.main import app


class AppLayoutTests(unittest.TestCase):
    def setUp(self):
        startup = patch("backend.app.main.init_default_user")
        self.addCleanup(startup.stop)
        self.startup = startup.start()
        self.client = TestClient(app).__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def test_health(self):
        self.assertEqual(self.client.get("/health").json(), {"ok": True})
        self.startup.assert_called_once_with()

    def test_frontend_pages(self):
        for url, relative in (
            ("/", "chat/index.html"),
            ("/login.html", "auth/login.html"),
        ):
            with self.subTest(url=url):
                page = self.client.get(url)
                self.assertEqual(page.status_code, 200)
                self.assertIn("text/html", page.headers["content-type"])
                self.assertEqual(page.content, (FRONTEND_FEATURES_DIR / relative).read_bytes())
                self.assertIn("掌柜智库", page.text)

    def test_route_contract(self):
        expected = {
            ("/api/register", "post"), ("/api/login", "post"),
            ("/api/logout", "get"), ("/login.html", "get"), ("/", "get"),
            ("/upload", "post"), ("/status", "get"), ("/query", "post"),
            ("/cancel/{session_id}", "post"), ("/stream/{session_id}", "get"),
            ("/sessions", "get"), ("/history/{session_id}", "get"), ("/health", "get"),
        }
        schema = self.client.get("/openapi.json").json()
        actual = {(url, verb) for url, ops in schema["paths"].items() for verb in ops}
        self.assertEqual(actual, expected)

    def test_sse_keeps_event_format(self):
        session_id = "offline-smoke"
        queue = asyncio.Queue()
        queue.put_nowait({"event": "delta", "data": "测试"})
        queue.put_nowait(None)
        with patch.dict(routes.sse_queues, {session_id: queue}):
            response = self.client.get(f"/stream/{session_id}")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/event-stream", response.headers["content-type"])
        self.assertEqual(response.text, "event: delta\ndata: 测试\n\n")

    def test_prompts_and_sample_docs(self):
        self.assertEqual(len(list(PROMPTS_DIR.glob("*.prompt"))), 4)
        self.assertTrue((DOCS_DIR / "hl3040网络说明书.pdf").is_file())

    def test_workflows_compile_without_model_credentials(self):
        for workflow, expected in (
            (KBImportWorkflow, "node_import_faiss"),
            (KBQueryWorkflow, "node_answer_output"),
        ):
            with self.subTest(workflow=workflow.__name__):
                graph = workflow().compile().get_graph()
                self.assertIn(expected, graph.nodes)
