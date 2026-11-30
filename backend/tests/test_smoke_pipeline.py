import unittest
from unittest.mock import patch

from scripts import smoke_pipeline


class PipelineSmokeTests(unittest.TestCase):
    def test_each_question_executes_the_workflow_once(self):
        with patch("backend.app.agent.query.main_graph.KBQueryWorkflow") as factory:
            run = factory.return_value.run
            run.return_value = {"answer": "offline answer"}
            self.assertTrue(smoke_pipeline.test_query())
        self.assertEqual(run.call_count, 2)
        self.assertEqual(
            len({c.args[0]["original_query"] for c in run.call_args_list}), 2
        )
        self.assertTrue(all(not c.kwargs for c in run.call_args_list))
